# gollama calibration on M2 Pro

## Step 0 baseline

Measurements used `bafca3602a93a56d289fc911f23880374e5c6586` on the Apple M2 Pro. The binary reported `llama.go bafca3602a93a56d289fc911f23880374e5c6586 (go1.27.5)`.
IOAccelerator utilization had to be below 5% before each measured arm.

| Checkpoint | Size in bytes | SHA-256 |
|---|---:|---|
| Qwen3.5-9B-Q4_K_M.gguf | 5,680,522,464 | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| Qwen3-8B-Q4_K_M.gguf | 5,027,783,488 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| Qwen3.8-27B-Q4_K_M.gguf | 19,403,678,976 | `53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb` |

### One active sequence

Each request used a 512-token prompt and a 256-token greedy completion. Decode throughput is the median across requests at each capacity.

| Model | Speculation | Cap 1 runs | Cap 8 runs | Cap 1 tok/s | Cap 8 tok/s | Retained | Exact text |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | off | 3 | 3 | 31.60 | 30.23 | 95.67% | yes |
| Qwen3.5-9B | auto | 3 | 3 | 31.27 | 29.73 | 95.07% | yes |
| Qwen3-8B | off | 3 | 3 | 33.93 | 32.76 | 96.55% | yes |
| Qwen3-8B | auto | 3 | 3 | 61.26 | 60.10 | 98.10% | yes |
| Qwen3.8-27B | off | 3 | 3 | 9.12 | 8.97 | 98.34% | yes |
| Qwen3.8-27B | auto | 3 | 3 | 9.10 | 8.85 | 97.24% | yes |

The pinned baseline missed the 98% retention target in 4 of the six comparisons. The prerequisite encode-overlap change subsequently passed all six checks with matching outputs. [Verification on main](https://github.com/jxsl13/goai/issues/1938#issuecomment-7693443555)

### Decode cost by active streams and context

Each isolated arm prefills the requested context, warms up three decode steps, then records nine timed steps.

| Model | Active | Context per stream | Prefill (s) | Decode step (ms) | Aggregate decode tok/s | Status |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 1 | 512 | 2.21 | 33.29 | 30.04 | measured |
| Qwen3.5-9B | 1 | 8192 | 24.73 | 34.84 | 28.70 | measured |
| Qwen3.5-9B | 1 | 32768 | 120.76 | 42.52 | 23.52 | measured |
| Qwen3.5-9B | 2 | 512 | 2.97 | 53.61 | 37.30 | measured |
| Qwen3.5-9B | 2 | 8192 | 47.35 | 58.73 | 34.06 | measured |
| Qwen3.5-9B | 2 | 32768 | 233.59 | 70.23 | 28.48 | measured |
| Qwen3.5-9B | 4 | 512 | 5.69 | 56.01 | 71.42 | measured |
| Qwen3.5-9B | 4 | 8192 | 94.57 | 64.99 | 61.55 | measured |
| Qwen3.5-9B | 4 | 32768 | 467.36 | 102.28 | 39.11 | measured |
| Qwen3.5-9B | 8 | 512 | 11.29 | 59.63 | 134.16 | measured |
| Qwen3.5-9B | 8 | 8192 | 189.29 | 82.87 | 96.54 | measured |
| Qwen3.5-9B | 8 | 32768 | 934.95 | 167.28 | 47.83 | measured |
| Qwen3.5-9B | 16 | 512 | 23.14 | 100.80 | 158.73 | measured |
| Qwen3.5-9B | 16 | 8192 | 378.01 | 152.30 | 105.06 | measured |
| Qwen3.5-9B | 16 | 32768 | 1870.37 | 344.76 | 46.41 | measured |
| Qwen3.5-9B | 32 | 512 | 44.63 | 181.44 | 176.36 | measured |
| Qwen3.5-9B | 32 | 8192 | 756.00 | 289.84 | 110.41 | measured |
| Qwen3.5-9B | 32 | 32768 |  |  |  | Estimated 40.30 GiB vs 24.96 GiB available |
| Qwen3.5-9B | 64 | 512 | 98.64 | 332.15 | 192.68 | measured |
| Qwen3.5-9B | 64 | 8192 |  |  |  | Estimated 25.81 GiB vs 24.96 GiB available |
| Qwen3.5-9B | 64 | 32768 |  |  |  | Estimated 73.81 GiB vs 24.96 GiB available |
| Qwen3-8B | 1 | 512 | 3.05 | 30.81 | 32.46 | measured |
| Qwen3-8B | 1 | 8192 | 31.45 | 39.24 | 25.48 | measured |
| Qwen3-8B | 1 | 32768 | 205.75 | 68.92 | 14.51 | measured |
| Qwen3-8B | 2 | 512 | 4.94 | 47.36 | 42.23 | measured |
| Qwen3-8B | 2 | 8192 | 60.28 | 68.91 | 29.02 | measured |
| Qwen3-8B | 2 | 32768 | 411.37 | 146.57 | 13.65 | measured |
| Qwen3-8B | 4 | 512 | 7.71 | 47.90 | 83.50 | measured |
| Qwen3-8B | 4 | 8192 | 119.00 | 99.34 | 40.27 | measured |
| Qwen3-8B | 4 | 32768 | 824.16 | 316.19 | 12.65 | measured |
| Qwen3-8B | 8 | 512 | 13.74 | 50.88 | 157.23 | measured |
| Qwen3-8B | 8 | 8192 | 239.27 | 181.19 | 44.15 | measured |
| Qwen3-8B | 8 | 32768 |  |  |  | Estimated 42.20 GiB vs 24.96 GiB available |
| Qwen3-8B | 16 | 512 | 25.82 | 84.71 | 188.88 | measured |
| Qwen3-8B | 16 | 8192 | 479.19 | 464.65 | 34.43 | measured |
| Qwen3-8B | 16 | 32768 |  |  |  | Estimated 78.21 GiB vs 24.96 GiB available |
| Qwen3-8B | 32 | 512 | 50.93 | 161.77 | 197.81 | measured |
| Qwen3-8B | 32 | 8192 |  |  |  | Estimated 42.24 GiB vs 24.96 GiB available |
| Qwen3-8B | 32 | 32768 |  |  |  | Estimated 150.24 GiB vs 24.96 GiB available |
| Qwen3-8B | 64 | 512 | 103.02 | 317.08 | 201.84 | measured |
| Qwen3-8B | 64 | 8192 |  |  |  | Estimated 78.29 GiB vs 24.96 GiB available |
| Qwen3-8B | 64 | 32768 |  |  |  | Estimated 294.29 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 1 | 512 | 7.56 | 110.73 | 9.03 | measured |
| Qwen3.8-27B | 1 | 8192 | 84.51 | 117.77 | 8.49 | measured |
| Qwen3.8-27B | 1 | 32768 | 403.54 | 141.38 | 7.07 | measured |
| Qwen3.8-27B | 2 | 512 | 10.08 | 167.95 | 11.91 | measured |
| Qwen3.8-27B | 2 | 8192 | 163.44 | 180.77 | 11.06 | measured |
| Qwen3.8-27B | 2 | 32768 | 791.71 | 214.51 | 9.32 | measured |
| Qwen3.8-27B | 4 | 512 | 19.56 | 181.23 | 22.07 | measured |
| Qwen3.8-27B | 4 | 8192 | 326.34 | 199.45 | 20.06 | measured |
| Qwen3.8-27B | 4 | 32768 |  |  |  | Estimated 28.14 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 8 | 512 | 38.89 | 191.13 | 41.86 | measured |
| Qwen3.8-27B | 8 | 8192 | 656.61 | 7012.32 | 1.14 | measured |
| Qwen3.8-27B | 8 | 32768 |  |  |  | Estimated 36.70 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 16 | 512 | 77.94 | 326.18 | 49.05 | measured |
| Qwen3.8-27B | 16 | 8192 |  |  |  | Estimated 29.83 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 16 | 32768 |  |  |  | Estimated 53.83 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 32 | 512 |  |  |  | Estimated 25.09 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 32 | 8192 |  |  |  | Estimated 40.09 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 32 | 32768 |  |  |  | Estimated 88.09 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 64 | 512 |  |  |  | Estimated 30.62 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 64 | 8192 |  |  |  | Estimated 60.62 GiB vs 24.96 GiB available |
| Qwen3.8-27B | 64 | 32768 |  |  |  | Estimated 156.62 GiB vs 24.96 GiB available |

### Measured points above each absolute per-stream floor

The balanced floor is 10 tok/s and the throughput floor is 5.3 tok/s. These are the highest tested counts that meet each floor. The table excludes the scheduler’s throughput-gain and memory checks.

| Model | Context per stream | Profile | Measured points | Highest qualifying count | Per-stream tok/s | Aggregate tok/s |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 512 | balanced | 7 | 8 | 16.77 | 134.16 |
| Qwen3.5-9B | 512 | throughput | 7 | 32 | 5.51 | 176.36 |
| Qwen3.5-9B | 8192 | balanced | 6 | 8 | 12.07 | 96.54 |
| Qwen3.5-9B | 8192 | throughput | 6 | 16 | 6.57 | 105.06 |
| Qwen3.5-9B | 32768 | balanced | 5 | 2 | 14.24 | 28.48 |
| Qwen3.5-9B | 32768 | throughput | 5 | 8 | 5.98 | 47.83 |
| Qwen3-8B | 512 | balanced | 7 | 16 | 11.81 | 188.88 |
| Qwen3-8B | 512 | throughput | 7 | 32 | 6.18 | 197.81 |
| Qwen3-8B | 8192 | balanced | 5 | 4 | 10.07 | 40.27 |
| Qwen3-8B | 8192 | throughput | 5 | 8 | 5.52 | 44.15 |
| Qwen3-8B | 32768 | balanced | 3 | 1 | 14.51 | 14.51 |
| Qwen3-8B | 32768 | throughput | 3 | 2 | 6.82 | 13.65 |
| Qwen3.8-27B | 512 | balanced | 5 | none |  |  |
| Qwen3.8-27B | 512 | throughput | 5 | 4 | 5.52 | 22.07 |
| Qwen3.8-27B | 8192 | balanced | 4 | none |  |  |
| Qwen3.8-27B | 8192 | throughput | 4 | 2 | 5.53 | 11.06 |
| Qwen3.8-27B | 32768 | balanced | 2 | none |  |  |
| Qwen3.8-27B | 32768 | throughput | 2 | 1 | 7.07 | 7.07 |

### Throughput saturation with more active streams

The following adjacent measured points had lower or equal total decode throughput after adding streams. These are measurements at a fixed context length per stream.

| Model | Context per stream | Prior streams | New streams | Prior tok/s | New tok/s | Change |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 32768 | 8 | 16 | 47.83 | 46.41 | -2.96% |
| Qwen3-8B | 8192 | 8 | 16 | 44.15 | 34.43 | -22.01% |
| Qwen3-8B | 32768 | 1 | 2 | 14.51 | 13.65 | -5.95% |
| Qwen3-8B | 32768 | 2 | 4 | 13.65 | 12.65 | -7.29% |
| Qwen3.8-27B | 8192 | 4 | 8 | 20.06 | 1.14 | -94.31% |

### Prompt chunk sizes

Values are medians across the recorded repetitions.

| Model | Mode | Streams | Rows | Runs | Cold tok/s | Warm tok/s | Cache hits | Cache misses | Cache bytes |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | chunks | 4 | 128 | 2 | 144.00 | 252.69 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 4 | 256 | 2 | 255.24 | 269.17 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 4 | 512 | 2 | 317.24 | 327.39 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 4 | 1024 | 2 | 316.65 | 331.55 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 4 | 2048 | 2 | 320.39 | 324.85 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 16 | 128 | 2 | 221.02 | 253.03 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 16 | 256 | 2 | 248.20 | 269.59 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 16 | 512 | 2 | 312.20 | 327.71 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 16 | 1024 | 2 | 324.37 | 331.52 | 0 | 0 | 0 |
| Qwen3-8B | chunks | 16 | 2048 | 2 | 317.32 | 324.65 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 4 | 128 | 2 | 185.93 | 231.52 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 4 | 256 | 2 | 208.28 | 254.29 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 4 | 512 | 2 | 314.59 | 324.83 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 4 | 1024 | 2 | 342.21 | 350.02 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 4 | 2048 | 2 | 344.43 | 349.65 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 16 | 128 | 2 | 218.10 | 230.95 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 16 | 256 | 2 | 245.62 | 254.59 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 16 | 512 | 2 | 315.46 | 324.56 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 16 | 1024 | 2 | 342.39 | 349.63 | 0 | 0 | 0 |
| Qwen3.5-9B | chunks | 16 | 2048 | 2 | 342.83 | 349.51 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 4 | 128 | 2 | 19.65 | 69.78 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 4 | 256 | 2 | 79.04 | 80.18 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 4 | 512 | 2 | 96.34 | 97.56 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 4 | 1024 | 2 | 101.14 | 102.55 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 4 | 2048 | 2 | 101.61 | 102.43 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 16 | 128 | 2 | 49.93 | 69.77 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 16 | 256 | 2 | 79.22 | 80.35 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 16 | 512 | 2 | 96.64 | 97.69 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 16 | 1024 | 2 | 101.58 | 102.47 | 0 | 0 | 0 |
| Qwen3.8-27B | chunks | 16 | 2048 | 2 | 100.93 | 102.06 | 0 | 0 | 0 |

### Expanded-weight cache

Values are medians across the recorded repetitions.

| Model | Mode | Streams | Rows | Runs | Cold tok/s | Warm tok/s | Cache hits | Cache misses | Cache bytes |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | cache-off | 1 | 512 | 2 | 264.92 | 327.66 | 0 | 0 | 0 |
| Qwen3-8B | cache-off | 16 | 512 | 2 | 314.83 | 331.07 | 0 | 0 | 0 |
| Qwen3-8B | cache-on | 1 | 512 | 2 | 301.77 | 322.58 | 231 | 77 | 3992977408 |
| Qwen3-8B | cache-on | 16 | 512 | 2 | 302.36 | 325.17 | 231 | 77 | 3992977408 |
| Qwen3.5-9B | cache-off | 1 | 512 | 2 | 265.89 | 324.39 | 0 | 0 | 0 |
| Qwen3.5-9B | cache-off | 16 | 512 | 2 | 305.42 | 315.78 | 0 | 0 | 0 |
| Qwen3.5-9B | cache-on | 1 | 512 | 2 | 292.77 | 306.05 | 168 | 56 | 3992977408 |
| Qwen3.5-9B | cache-on | 16 | 512 | 2 | 278.14 | 294.97 | 168 | 56 | 3992977408 |

### Scheduler iteration with prompt and decode work

Active sequences start with a 512-token prefix. A new sequence takes one chunk while each active sequence advances by one token. The production scheduler uses one fused call when the combined batch fits its recorder. Otherwise the timed iteration includes a prefill call followed by a decode call.

| Model | Decoding streams | Prompt rows | Runs | Production path | Median step (ms) |
|---|---|---|---|---|---|
| Qwen3-8B | 4 | 128 | 2 | fused-mixed | 646.93 |
| Qwen3-8B | 4 | 256 | 2 | fused-mixed | 1186.54 |
| Qwen3-8B | 4 | 512 | 2 | split-prefill-then-decode | 1611.37 |
| Qwen3-8B | 4 | 1024 | 2 | split-prefill-then-decode | 3139.79 |
| Qwen3-8B | 4 | 2048 | 2 | split-prefill-then-decode | 6360.11 |
| Qwen3-8B | 16 | 128 | 2 | fused-mixed | 655.36 |
| Qwen3-8B | 16 | 256 | 2 | fused-mixed | 1196.47 |
| Qwen3-8B | 16 | 512 | 2 | split-prefill-then-decode | 1647.36 |
| Qwen3-8B | 16 | 1024 | 2 | split-prefill-then-decode | 3173.65 |
| Qwen3-8B | 16 | 2048 | 2 | split-prefill-then-decode | 6395.02 |
| Qwen3.5-9B | 4 | 128 | 2 | split-prefill-then-decode | 613.16 |
| Qwen3.5-9B | 4 | 256 | 2 | split-prefill-then-decode | 1060.09 |
| Qwen3.5-9B | 4 | 512 | 2 | split-prefill-then-decode | 1638.09 |
| Qwen3.5-9B | 4 | 1024 | 2 | split-prefill-then-decode | 2982.99 |
| Qwen3.5-9B | 4 | 2048 | 2 | split-prefill-then-decode | 5915.59 |
| Qwen3.5-9B | 16 | 128 | 2 | split-prefill-then-decode | 656.89 |
| Qwen3.5-9B | 16 | 256 | 2 | split-prefill-then-decode | 1103.28 |
| Qwen3.5-9B | 16 | 512 | 2 | split-prefill-then-decode | 1681.31 |
| Qwen3.5-9B | 16 | 1024 | 2 | split-prefill-then-decode | 3029.02 |
| Qwen3.5-9B | 16 | 2048 | 2 | split-prefill-then-decode | 5957.67 |
| Qwen3.8-27B | 4 | 128 | 2 | split-prefill-then-decode | 2038.89 |
| Qwen3.8-27B | 4 | 256 | 2 | split-prefill-then-decode | 3444.35 |
| Qwen3.8-27B | 4 | 512 | 2 | split-prefill-then-decode | 5516.72 |
| Qwen3.8-27B | 4 | 1024 | 2 | split-prefill-then-decode | 10264.87 |
| Qwen3.8-27B | 4 | 2048 | 2 | split-prefill-then-decode | 20267.36 |
| Qwen3.8-27B | 16 | 128 | 2 | split-prefill-then-decode | 2177.86 |
| Qwen3.8-27B | 16 | 256 | 2 | split-prefill-then-decode | 3635.35 |
| Qwen3.8-27B | 16 | 512 | 2 | split-prefill-then-decode | 5831.32 |
| Qwen3.8-27B | 16 | 1024 | 2 | split-prefill-then-decode | 10575.51 |
| Qwen3.8-27B | 16 | 2048 | 2 | split-prefill-then-decode | 20958.77 |

### Speculation crossover

Each arm requests up to 600 tokens for the code-edit workload. Inter-token latency is the median of the per-stream medians.

| Model | Active streams | Speculation | Runs | Aggregate tok/s | Inter-token latency (ms) | Runs at full output budget | Accepted draft tokens | Rejected draft tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 1 | auto | 3 | 117.73 | 0.0 | 3 | 1641 | 180 |
| Qwen3.5-9B | 1 | off | 3 | 31.55 | 31.7 | 3 | 0 | 0 |
| Qwen3.5-9B | 4 | auto | 3 | 96.00 | 0.0 | 3 | 6322 | 803 |
| Qwen3.5-9B | 4 | off | 3 | 56.93 | 56.1 | 3 | 0 | 0 |
| Qwen3.5-9B | 8 | auto | 3 | 119.97 | 0.0 | 3 | 11827 | 1161 |
| Qwen3.5-9B | 8 | off | 3 | 105.51 | 60.9 | 3 | 0 | 0 |
| Qwen3.5-9B | 16 | auto | 3 | 131.59 | 105.1 | 3 | 282 | 0 |
| Qwen3.5-9B | 16 | off | 3 | 131.66 | 105.2 | 3 | 0 | 0 |
| Qwen3.5-9B | 32 | auto | 3 | 148.97 | 194.7 | 3 | 0 | 0 |
| Qwen3.5-9B | 32 | off | 3 | 149.10 | 194.5 | 3 | 0 | 0 |

### Matched-output speculation comparison

The ratio uses complete pairs whose prompt counts, completion counts and generated text match across speculation modes.

| Model | Active streams | Complete pairs | Matched-output pairs | Median paired decode ratio |
|---|---|---|---|---|
| Qwen3.5-9B | 1 | 3 | 3 | 3.73× |
| Qwen3.5-9B | 4 | 3 | 3 | 1.69× |
| Qwen3.5-9B | 8 | 3 | 0 |  |
| Qwen3.5-9B | 16 | 3 | 3 | 1.00× |
| Qwen3.5-9B | 32 | 3 | 3 | 1.00× |

## Metal KV pool growth

On the Apple M2 Pro with Go 1.27.5, the Step 8 allocation probe opened the
Qwen3.5-9B Q4_K_M checkpoint with two slots and a 16,384-token pool. This
checkpoint has SHA-256
`e8dd94817e95d6c0939102049d068418269978377b13616c4726235e232841fe`.

The pool committed 64 KV pages initially (64 MiB with this checkpoint). At
position 2,049 it committed another 256 pages. The Metal allocator reported
exactly 268,435,456 additional bytes, with 320 pages committed in total.

```sh
GOAI_TEST_PAGED_QWEN_GGUF=/path/to/Qwen3.5-9B-Q4_K_M.gguf \
  go test ./nlp/gpu -run '^TestMetalPagedQwen9BExtentAllocation$' -count=1 -v
```

The native fixtures compare paged and contiguous logits, check both Metal
attention paths with reordered pages across three extents, and verify that a
simulated warning rolls back an incomplete allocation. Committed pages remain
usable under a warning and growth resumes after it clears.

## Idle Qwen3.5-9B acceptance

The Apple M2 Pro ran GoAI at
`4949af4a1a7bac8b5667c6e904c640fa27817b07` with Go 1.27.5. The checkpoint
is the Qwen3.5-9B Q4_K_M file listed in the Step 0 table above. GPU utilization
was 1% at the cold start. Calibration took 18.72 seconds and the full
`--calibrate only` command returned in 19.57 seconds. The plan admitted up
to 16 streams and allowed 262,144 tokens per request. Three consecutive cache
hits reported identical plans.

Each single-stream arm used the Step 0 prompt, requested 256 greedy output
tokens, and started with GPU utilization below 5%. Automatic and
`--parallel 1` starts alternated. All six pairs returned the requested output
budget and identical completion text.

| Speculation | Matched pairs | Automatic decode tok/s | `--parallel 1` decode tok/s | Retained |
|---|---:|---:|---:|---:|
| off | 3 | 29.86 | 30.26 | 98.70% |
| auto | 3 | 29.46 | 29.84 | 98.73% |

## Dense-model startup after calibration

Qwen3-8B on the same M2 Pro used the Q4_K_M checkpoint listed in Step 0.
Before this change, the calibration completed but serving startup asked
Metal to reserve 13,061,062,656 KV bytes with only 9,356,476,416 bytes
remaining in the working-set budget. With a bounded temporary pool and a
fresh memory reading after calibration, the first serving start completed
and exposed the full 40,960-token context. Its calibration took 18.99 seconds.

GPU utilization was below 5% before every measured launch and request.
All six 512-input, 256-output pairs matched in completion text.

| Speculation | Matched pairs | Automatic decode tok/s | `--parallel 1` decode tok/s | Retained |
|---|---:|---:|---:|---:|
| off | 3 | 31.60 | 31.63 | 99.93% |
| auto | 3 | 57.78 | 57.68 | 100.17% |

The Qwen3.8-27B checkpoint was 3.64 GiB over the available default budget
before KV allocation on this host. That arm did not reach serving.

## Short serving trace under memory pressure

Go 1.27.5 on the same M2 Pro replayed the Qwen3.5-9B Q4_K_M short workload
from the serving sweep. The client cap was 64, with 64 requests, up to 256
output tokens per request, and the same Poisson trace (32 arrivals/s, seed
1867). GPU utilization was below 5% before each measured launch and trace.

| GoAI revision | Slots | Shared KV tokens | Completed | Output tok/s | Median per-stream ITL |
|---|---:|---:|---:|---:|---:|
| `da7ee9327efa1a2d6c90399e8152cba53169fde9` | 35 | 4,480 | 37/64 | 74.06 | 171.24 ms |
| This change | 16 | 101,344 | 64/64 | 133.49 | 90.23 ms |
| This change, `--parallel 16` | 16 | 183,232 | 64/64 | 143.23 | 96.34 ms |

The baseline panicked when an idle slot exposed a recurrent checkpoint after
its KV pages had been released. Its startup probe measured only one decode
width. This change bounds automatic allocation by the widest measured decode
step or mature serving observation, and accounts for pending prompt pages
before admission. The candidate had 12.66 GiB of host memory available after
calibration, versus 10.55 GiB for the baseline, so the two throughput values
describe the replay outcomes under their respective memory plans.

Automatic serving met the 100 ms median per-stream ITL target on this
trace and reached 93.2% of the explicit 16-slot throughput. This arm
remains below the 95% throughput target.

### Matched Qwen3.5-9B scheduler replay

The M2 Pro replayed the same 64-request trace on Go 1.27.5 at
`fb571b4d944cc8e126d377c24d560a400bb7fd46`. Each arm had 16 slots,
32,768 shared KV tokens, an 8,192-token request limit and a 32-row mixed
prompt chunk. The controlled arms matched standalone prefill width and
differed in automatic admission versus explicit `--parallel 16`.
The GPU was below 5% before each launch and measured request trace.

| Standalone prefill rows | Admission | Completed | Output tok/s | Median per-stream ITL |
|---:|---|---:|---:|---:|
| 512 | automatic | 64/64 | 133.64 | 90.23 ms |
| 512 | explicit 16 | 64/64 | 143.11 | 96.38 ms |
| 256 | automatic | 64/64 | 133.06 | 90.69 ms |
| 256 | explicit 16 | 64/64 | 142.58 | 96.79 ms |

With requests queued in the 512-row baseline, the automatic server used
15 slots in 78 of 106 one-second samples and 16 slots in 27. The explicit
server used 16 slots in 87 of 88 samples with a queue.

Using a shared timing baseline when only one adjacent width has mature
measurements, automatic admission kept all 16 slots occupied in all 88
one-second samples with requests queued. It completed 64/64 at 143.38
output tok/s, 107.3% of the matched automatic baseline and 100.2% of
the explicit 16-slot result. Median per-stream ITL was 96.26 ms, below
the 100 ms balanced target. This checks one workload at a client cap
of 64 against the explicit 16-slot configuration.

At 320 initial KV tokens per stream, isolated decode-step medians were
90.39 ms at width 15 and 96.75 ms at width 16 (three interleaved runs
per width). Aggregate steady-state decode rates were similar at those
two widths. The replay also includes prompt admission, prefill, and
request turnover.

### Default startup with a tight calibration pool

When the provisional KV pool had no spare space beyond one serving context,
the temporary 2,048-token pool fit the one- and two-stream calibration
points. Four streams ran out of pages before the end of the timing window,
and the startup plan opened two slots. The startup diagnostic ended after
recording that plan.

Reserving 8,704 probe tokens when the serving budget can fit them covers
the same short grid through width 16, including the final timed steps.
With default tuning, a fresh Qwen3.5-9B calibration finished in 18.60
seconds and opened 16 slots with 104,480 shared KV tokens. All 64 requests
completed at 143.11 output tok/s and 96.40 ms median per-stream ITL.

## Mixed serving and shared recurrent checkpoints

On the same M2 Pro, the 64-request mixed trace used a client cap of 16,
a Poisson arrival rate of 32/s with seed 1867, and the Qwen3.5-9B Q4_K_M
checkpoint listed above. Two requests contained 8,192 input tokens. Every
arm started below 5% GPU utilization. GoAI used Go 1.27.5. The llama.cpp
Mac ARM64 release was b13267 at `fe1563f36` with 16 slots and a shared
KV pool.

| Engine and settings | Completed | Output tok/s | Median per-stream ITL | Median cached long-prompt tokens |
|---|---:|---:|---:|---:|
| GoAI `333434cda`, automatic | 64/64 | 73.75 | 96.30 ms | 0 |
| llama.cpp b13267, explicit 16 | 64/64 | 83.51 | 126.67 ms | 3,838 |
| GoAI `333434cda`, explicit 16 | 64/64 | 99.30 | 96.57 ms | 4,128 |
| GoAI with shared checkpoint retention, automatic | 64/64 | 91.66 | 96.42 ms | 3,840 |

The previous eviction order let slot-private snapshots displace checkpoints
shared across all slots. A native regression that allows only two
checkpoints reproduced the loss of a 512-token prefix after two short
prompts. The new eviction order retains the shared checkpoint.

The automatic baseline selected a 256-row standalone prefill pass and
the candidate selected 512 rows. Both used 32-row mixed prompt chunks.
The candidate recovered the long-prefix cache hit, but its aggregate
throughput reached 92.3% of the explicit GoAI reference on this trace.

### Cache-only prompt processing

The Metal scheduler reserves the last prompt token for a decode step that
samples its logits. Earlier prompt chunks only need to update KV and
recurrent state. Skipping their vocabulary projection and argmax changed
the median Qwen3.5-9B processing time on the M2 Pro from 147.16 to 142.10 ms
for a 32-row chunk and from 1,003.07 to 997.82 ms for 256 rows. These were
ten interleaved repetitions per path with a 512-token starting position.

The matched replay used Go 1.27.5, the same checkpoint and traces as above,
a 65,536-token shared KV pool, a 9,216-token request limit, and 256
standalone and 32 mixed prompt rows. Every arm completed all 64 requests.

| Trace | Client cap | Previous output tok/s | Cache-only output tok/s | Previous median per-stream ITL | Cache-only median per-stream ITL |
|---|---:|---:|---:|---:|---:|
| mixed | 16 | 91.39 | 92.48 | 96.28 ms | 96.40 ms |
| long | 8 | 25.21 | 25.33 | 74.71 ms | 74.79 ms |

### Terminal page checkpoints

The two long prompts in the mixed trace shared 8,173 tokens. The previous
periodic checkpoint restored 7,680 tokens for the cache hit. Saving the
last complete page before the prompt tail restored 8,160 tokens and left
the final prompt token for sampling.

On the M2 Pro with Go 1.27.5, automatic serving completed all 64 requests
in each arm. The control was `a4eeda03f39bd73a8b0efa662c460cd6715e3bfb`.
Both builds used a 65,536-token shared KV pool, a 9,216-token request limit,
256 standalone prompt rows and 32 mixed prompt rows. GPU utilization was
0% before the measured requests. The long pair ran in reverse engine order.

| Trace | Client cap | Previous output tok/s | Terminal checkpoint output tok/s | Previous median per-stream ITL | Terminal checkpoint median per-stream ITL |
|---|---:|---:|---:|---:|---:|
| mixed | 16 | 92.43 | 94.14 | 96.36 ms | 96.39 ms |
| long | 8 | 25.32 | 30.66 | 74.77 ms | 75.32 ms |

Physical prefill in the long trace fell from 13,631 to 10,271 tokens.
The explicit 16-slot control reached 100.49 output tok/s in the mixed
trace, with 96.42 ms median per-stream ITL.

### Long prompts in the adaptive admission queue

Adaptive admission now compares decode widths at the proposed KV footprint
when estimating aggregate throughput. The per-stream floor still includes
the candidate's full context. The prior controller rejected an 8,192-token
prompt at the head of the queue even when the predicted stream rate cleared
the floor. Removing the matched-context calculation reproduces that
rejection in a regression test.

The M2 Pro replay used Go 1.27.5, the same Qwen3.5-9B Q4_K_M weights, 64
requests, 16 clients, a 22,528-token shared KV pool and a 9,216-token request
limit. The trace used 32 arrivals/s and seed 1867. GPU utilization was 0%
before each run. All GoAI arms used 256 standalone and 32 mixed prompt
rows. The original automatic build at `e2dd7e8fa` sampled rejected decisions
in its server log.

| Engine and settings | Completed | Output tok/s | Median per-stream ITL | Median time to first token |
| --- | ---: | ---: | ---: | ---: |
| GoAI, previous automatic | 64/64 | 93.89 | 96.57 ms | 95.66 s |
| GoAI, matched-context automatic | 64/64 | 100.41 | 96.41 ms | 97.60 s |
| GoAI, explicit 16 slots | 64/64 | 100.41 | 96.49 ms | 96.70 s |
| llama.cpp b13304, explicit 16 slots | 64/64 | 84.25 | 126.22 ms | 74.90 s |

Every arm emitted 15,936 output tokens. The new automatic run matched
the explicit throughput and met the 100 ms balanced ITL target on this
trace. The pool was reduced from the earlier 65,536-token replay after
the larger allocation exceeded available host memory.

### Append-only Qwen attention during cache-only prefill

In the final paged Qwen attention layer, a cache-only pass normalizes and
projects keys and values, applies rotary embedding to the keys, and appends
both tensors. The pass skips the query and gate projection, the read of
prior KV pages for attention, and the attention output projection. Prefill
that produces logits still runs the entire layer.

A Qwen3.5-9B timing run on the M2 Pro forked a valid cached prefix before
each sample. Seven interleaved repetitions gave these median append times.

| Starting position | Prompt rows | Previous | Append-only |
| ---: | ---: | ---: | ---: |
| 512 | 32 | 141.01 ms | 138.76 ms |
| 512 | 256 | 998.33 ms | 985.95 ms |
| 4,096 | 32 | 178.54 ms | 171.89 ms |
| 4,096 | 256 | 1,045.66 ms | 1,028.79 ms |

The 64-request mixed replay used Go 1.27.5, 16 clients, the same checkpoint,
and the same 22,528-token pool and 9,216-token request limit. Every arm
completed all requests and emitted 15,936 output tokens.

| Engine | Output tok/s | Median per-stream ITL | Median time to first token |
| --- | ---: | ---: | ---: |
| GoAI `51322edc9` | 100.18 | 96.36 ms | 96.72 s |
| GoAI, append-only final layer | 101.55 | 96.35 ms | 95.97 s |
| llama.cpp b13304, explicit 16 slots | 84.34 | 126.22 ms | 74.95 s |

A fixture and the real checkpoint produced identical next-token logits
after cache-only and predicting prefill across page boundaries. An
intentionally altered rotary position scale failed the checkpoint test.

### Paired Metal projections for two decoding streams

On M2 Pro, the paired Q4_K and Q6_K decode kernel unpacks each weight
once for two active sequences. An eight-lane team accumulates each
output column independently for both sequences. Dispatch covers the
measured narrow attention shapes and the 12,288-input, 4,096-output
Q6_K down projection.

The same-process projection screen used two activations. At 4,096
inputs and 1,024 outputs, Q4_K took 104.41 µs before and 90.93 µs after,
and Q6_K took 67.73 µs before and 38.33 µs after. The Q6_K down
projection took 338.17 µs before and 322.51 µs after. The tested
vocabulary shapes favored the existing matrix kernel.

GoAI used the paged binary16 cache and the same GGUFs on either side.
Reported step times are medians after three warm-up steps. At 512 cached
tokens, llama.cpp b13304 used the same checkpoints in
`llama-batched-bench` with flash attention enabled and 64 decode steps.
The step counts and prompt token streams differed between harnesses.

| Model | Sequences × cached tokens | Original step | Paired step | llama.cpp step |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 1 × 512 | 33.05 ms | 33.07 ms | 34.25 ms |
| Qwen3.5-9B | 2 × 512 | 53.91 ms | 53.73 ms | 58.98 ms |
| Qwen3.5-9B | 2 × 2,048 | 56.46 ms | 56.24 ms | — |
| Qwen3-8B | 1 × 512 | 31.66 ms | 31.74 ms | 29.60 ms |
| Qwen3-8B | 2 × 512 | 46.93 ms | 46.96 ms | 49.93 ms |
| Qwen3-8B | 2 × 2,048 | 52.42 ms | 52.40 ms | — |

The two GoAI versions generated identical token streams in every case.
Native tests matched CPU-reference outputs with mapped weights and an odd
output width. Deliberately substituting the first input for the second
failed the reference checks for both formats.

### Fused Metal residuals for paired projections

The two-row Q4_K and Q6_K projection can add directly into the residual.
Unsupported shapes keep the recorder barrier for the fallback. The Metal
profiler recorded 16 fused Q6_K down projections in one paged
Qwen3.5-9B decode step.

Twelve interleaved projection runs on the M2 Pro produced identical
float32 outputs after a sequence of residual adds.

| Format and projection | Separate add | Fused add |
| --- | ---: | ---: |
| Q4_K, 4,096 × 1,024 | 95.55 µs | 90.49 µs |
| Q6_K, 4,096 × 1,024 | 105.67 µs | 101.36 µs |
| Q6_K, 12,288 × 4,096 | 322.82 µs | 320.36 µs |

GoAI's two-stream paged replay used the same GGUFs and prompt tokens for
both builds. Step times are medians after three warm-up steps. At 512
cached tokens, llama.cpp b13304 used the same checkpoints with flash
attention and 64 decode steps. The prompt streams and step counts
differed across harnesses.

| Model | Cached tokens per stream | Separate add | Fused add | llama.cpp step |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 512 | 53.72 ms | 53.76 ms | 58.96 ms |
| Qwen3.5-9B | 2,048 | 56.15 ms | 56.09 ms | — |
| Qwen3-8B | 512 | 46.97 ms | 46.93 ms | 49.88 ms |
| Qwen3-8B | 2,048 | 52.42 ms | 52.28 ms | — |

All GoAI token streams matched. The full-model differences were small.
The mapped test verified bit-identical residual outputs at an odd
output width and detected a deliberately omitted residual add.

### Q4_K prompt projection ordering on M2 Pro

The short Q4_K projection groups the two halves of a 25–32-token
prompt for nearby output tiles in one grid stripe. This improves reuse
of the quantized weights while keeping each output’s accumulation
order. The 64-thread workgroups still calculate 16 output columns.

An isolated 32-token screen rotated real 9B checkpoint weights through
both grid orders. All output bits matched. Timings are GPU medians per
projection. The screening shader also unrolled the outer weight loop
by two. The production comparison below changed the grid order alone.

| Inputs × outputs | Original grid | Striped grid |
| ---: | ---: | ---: |
| 4,096 × 1,024 | 107.02 µs | 102.20 µs |
| 4,096 × 4,096 | 302.29 µs | 285.80 µs |
| 4,096 × 8,192 | 573.53 µs | 544.86 µs |
| 4,096 × 12,288 | 846.38 µs | 799.76 µs |
| 12,288 × 4,096 | 903.00 µs | 861.92 µs |

The cache-only checkpoint replay forked a valid 512-token paged prefix
before every measured append. Each process discarded two warm-up
samples per length. The 9B profile recorded 127 striped projections
for one 32-token append.

| Model | Appended tokens | Original | Striped |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B | 32 | 139.89 ms | 135.62 ms |
| Qwen3.5-9B | 256 | 986.25 ms | 986.42 ms |
| Qwen3.5-2B | 32 | 37.69 ms | 36.37 ms |
| Qwen3.5-2B | 256 | 200.21 ms | 200.59 ms |

The same 32-token 9B replay took 243.64 ms with transient
FP16 weight expansion and 207.53 ms with the 4 GB expanded
weight cache. The mapped Q4_K path was faster than either.

GoAI used Go 1.27.5, the same paged prompts in both arms, and three
warm-up and nine timed decode steps. The GoAI token streams matched.
llama.cpp b13304 used the same GGUFs, flash attention, and 64 decode
steps. Its generated prompt tokens and step count differed.

| Model | Streams × cached tokens | Original prefill tok/s | Striped prefill tok/s | Original step | Striped step | llama.cpp step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 1 × 512 | 316.37 | 316.40 | 33.10 ms | 32.97 ms | 34.12 ms |
| Qwen3.5-9B | 2 × 512 | 344.37 | 344.24 | 53.75 ms | 53.75 ms | 58.84 ms |
| Qwen3.5-2B | 1 × 512 | 1,265.89 | 1,270.46 | 10.96 ms | 11.14 ms | 10.27 ms |

A ragged 1,031-column regression checked the 25-, 31- and 32-token
outputs against the existing expanded-weight multiplication and
checked the guard after the destination. Forcing both grid slices
to compute the first 16 tokens made the regression fail.

## Latency profile and mixed context admission

The latency profile compares the estimated decode step with the
single-stream rate at the shortest admitted context. It requires
98% of that rate before adding a sequence. An explicit stream rate
still selects an absolute floor. Calibration records now distinguish
profiles and explicit rate floors because they can change the probe
width.

Go 1.27.5 on the M2 Pro compared the candidate with main at
`7f93cb93c`. Both ran two simultaneous requests per replay,
with three interleaved repetitions per checkpoint and speculation
setting. Each request used the same 512-token input and 128 output
tokens. The checkpoints match the Step 0 table. All GoAI arms
generated identical output. Each tested server chose or was given one
slot, so the results measure a protected decode rate while another
request waits.

| Model | Speculation | Original latency profile | New latency profile | Explicit one slot | Retained |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | off | 30.26 tok/s | 30.32 tok/s | 30.31 tok/s | 100.02% |
| Qwen3.5-9B | auto | 29.70 tok/s | 29.71 tok/s | 29.71 tok/s | 99.97% |
| Qwen3-8B | off | 31.65 tok/s | 31.65 tok/s | 31.67 tok/s | 99.93% |
| Qwen3-8B | auto | 36.07 tok/s | 36.09 tok/s | 35.97 tok/s | 100.36% |

In a second replay, a 2,048-token request arrived after the first token
of a 512-token request. Each request generated 96 tokens, with
speculation disabled. Both checkpoint arms kept the second response
behind the first and generated identical output to the one-slot
reference.

| Model | Request | Explicit one slot | New latency profile | Retained |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | short | 30.42 tok/s | 30.32 tok/s | 99.68% |
| Qwen3.5-9B | long | 29.49 tok/s | 29.49 tok/s | 100.02% |
| Qwen3-8B | short | 31.78 tok/s | 31.70 tok/s | 99.74% |
| Qwen3-8B | long | 29.32 tok/s | 29.32 tok/s | 100.00% |

The 9B profile-switch check reused the latency record for balanced on
main, which produced a 16-slot balanced plan from that record.
The candidate calibrated balanced independently, chose 11 slots,
and then reused the balanced record when restarted. The host refused
the Qwen3.8-27B default plan before reserving KV in this session. Its
available memory was 2.72 GiB below the plan requirement.

A later run on Qwen3.8-27B Q4_K_M closed that gap. Two simultaneous requests
had 512 different prompt tokens each and 128 output tokens, in three
interleaved repetitions. The profile planned one slot in all six starts, so
one request waited for the other. The output matched the one-slot server.
Prompt lookup speeds up the two prompts by different amounts, so the table
lists them separately.

| Speculation | Prompt | Explicit one slot | Latency profile | Retained |
| --- | --- | ---: | ---: | ---: |
| off | both | 9.15 tok/s | 9.15 tok/s | 100.06% |
| auto | prompt A | 12.85 tok/s | 12.85 tok/s | 100.0% |
| auto | prompt B | 35.38 tok/s | 35.36 tok/s | 99.9% |

A scheduler fixture verifies that a 90.9% retention transition is
rejected and that equally long requests can still share a step when
their own reference rates meet the target. A mixed-length case checks
that the shortest running or queued request supplies the baseline.

## 48-token Q4_K prompt appends and mixed serving

On the M2 Pro, the homogeneous mapped Q4_K path can pack and dispatch
48 tokens together. Two workgroups cover 24 tokens each. Against the
previous path on Qwen3.5-9B projection weights, the 4,096 × 8,192
projection fell from 1,068 to 822 µs and the 12,288 × 4,096 projection
fell from 1,598 to 1,300 µs. Output bits matched across five shapes,
including a regression test with a ragged 1,031-column output.

Full-model cache-only appends forked the same 512-token prefix on
both arms, with two interleaved process runs and 14 timed appends per
arm. Go 1.27.5 ran both arms on the M2 Pro.

| Checkpoint | Original 48 | Single dispatch 48 | Original 256 | Single dispatch 256 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B Q4_K_M | 217.14 ms | 211.07 ms | 986.91 ms | 986.09 ms |
| Qwen3.5-2B Q4_K_M | 56.47 ms | 52.99 ms | 199.95 ms | 199.96 ms |

A separate experiment grouped independent Qwen decode rows and prompt
rows into one forward pass. On the 9B checkpoint, 16 decode and 16
prompt rows took 155.86 ms versus 176.69 ms in separate passes. With
16 decode and 32 prompt rows the combined step took 242.68 ms versus
231.72 ms in separate passes.

In a 32-request replay with 16 fixed slots, both separate-pass GoAI
controls served 73.89 and 78.60 tok/s and had median inter-token
latencies of 105.79 and 104.91 ms. Restricting the combined path to
32 total rows yielded 61.04 tok/s and 106.75 ms. Clipping prompt
chunks to fit instead yielded 74.01 tok/s and 165.51 ms. The latest
rolling llama.cpp build, b13304, served 70.64 tok/s with 127.52 ms
median inter-token latency and 35.49 s median time to first token,
versus 66.83 s for the faster GoAI control. Every arm generated 7,744
tokens, with some response digests differing. These replay results
support retaining separate prompt and decode forwards in this scheduler.

## Routed Qwen calibration and memory resampling

The fallback now estimates Qwen3.6 decode traffic from the selected
experts. At each width it counts the maximum distinct experts those
rows can select, capped at the size of the bank. The memory plan
still reserves every expert. Calibration cycles through distinct
prompt tokens so the measured batch can exercise different routes.

The original startup rejected a usable plan immediately after a
temporary decoder closed. In one native probe, the first host
sample reported 10.04 GiB available and the next sample reported
14.75 GiB after 250 ms. On a failed fit, the planner now resamples
for up to 1.25 seconds while applying the same memory formula and
reserve. [XNU host statistics implementation](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/host.c)

Go 1.27.5 on the M2 Pro served the first 16 layers of the Qwen3.6
35B checkpoint from Table B. llama.cpp copied the retained weights
without re-quantization. Each replay sent six distinct prompts with
80 greedy output tokens per request. Both GoAI arms used an
8,192-token pool, a 22 tok/s admission floor, and speculation off.
The memory-resample control kept the full-bank timing estimate
and repeated probe tokens.

| Engine and replay | Slots | Output tok/s | Median per-stream ITL |
| --- | ---: | ---: | ---: |
| GoAI memory-resample control, two runs | 4 | 100.14 | 33.15 ms |
| GoAI routed calibration, two runs | 6 | 124.29 | 43.87 ms |
| llama.cpp b13327, two runs | 4 | 137.74 | 23.31 ms |
| GoAI routed calibration, between peer runs | 6 | 123.72 | 43.78 ms |

The routed probes measured one, two, four and eight streams.
The control measured one stream before applying its serving cap.
All requests completed. Nine of twelve paired GoAI responses
matched byte for byte. Serving recorded zero pageouts and swapouts.
One routed run recorded two pageouts before the timed replay, and one
control launch still refused the fit before a successful retry.

With the default reserve on the sampled host, the full Qwen3.8-27B
and Qwen3.6-35B checkpoints needed another 5.75 and 8.22 GiB,
respectively. The separate Qwen4-35B shard set declares
`qwen4exp`, which the integrated server did not load at the time. It
does now, see the [Qwen4 notes](perf-notes-qwen4.md).

## Short Q8_0 projections in routed Qwen decode

At six streams, the 16-layer Qwen3.6 fixture from the previous
section spent about 6.9 ms per profiled step in routed expert down
projections and about 6.0 ms in the shared expert's Q8_0 down
projections. The latter have 512 inputs and 2,048 outputs. On the
M2 Pro, the existing Q8_0 matrix tile now handles this input width
for batches of four through eight rows and at least 2,048 outputs.

Go 1.27.5 ran the same fixture, with SHA-256
`1502abbe444cac227ad048a96961e4e8c33ae68849a3260677be953936486e10`.
The decode probe warmed 128 tokens per stream. Each process run
then timed 15 decode steps after three warm-ups. These medians use
two alternating launches per arm and width.

| Active streams | Original decode tok/s | Short Q8_0 tile tok/s |
| --- | ---: | ---: |
| 4 | 122.04 | 122.64 |
| 6 | 137.39 | 139.72 |
| 8 | 146.30 | 149.38 |

Two alternating serving replays kept the same 22 tok/s admission
floor, 8,192-token pool, and six requests of 80 generated tokens.
GoAI rose from 125.37 to 126.55 output tok/s, and median per-stream
ITL fell from 43.57 to 43.27 ms. The official llama.cpp b13327
build reached 136.25 tok/s and 23.06 ms on the same fixture and
requests. The GoAI arms both admitted six streams. Ten of twelve
paired completions matched byte for byte, and the timed replays
recorded zero pageouts and swapouts.

On six-stream logit snapshots before and after the timed steps,
normalized RMS error was at most 0.000212 versus the original
projection path, and all sampled argmax IDs matched. A native
6 × 512 × 2,049 test checks scalar accuracy, a partial output
tile, and destination bounds. Disabling the short matrix route
fails its dispatch assertion.

Split-SIMD and paired-column Q5_K expert down projections, independent
gate/up SIMD dispatch, and a concurrent recorder held near the
original throughput. Moving the grouped expert path into short
decode lowered six-stream throughput to about 115 tok/s. The
indexed expert path remains in use at those widths.

## Accounting for LoRA before choosing KV capacity

On the M2 Pro with Go 1.27.5, the Qwen3-4B-Instruct-2507 Q4_K_M
16-stream replay used the rank-16 layouts from the
[serving sweep](perf-notes-serving-sweep.md). The base decoder allocated
2,760,491,008 bytes. The table compares the additional resident weights
reported by the planner with the change in Metal allocation immediately
after construction. The previous planner at `c98ce9d10` counted zero
adapter bytes for all three layouts.

| Three loaded adapters | Planned bytes | Measured bytes | Extra scratch bytes per row |
| --- | ---: | ---: | ---: |
| All projections | 615,776,256 | 615,776,256 | 1,728 |
| Disjoint layers | 205,258,752 | 205,258,752 | 1,344 |
| Disjoint targets | 165,150,720 | 165,150,720 | 448 |

The profile reserves grouped QKV bands before the device selects its
kernels. A device using only separate projections may use less when
adapters cover a subset of QKV. Scratch includes the widest intermediate
projection and one mask per distinct rank layout.

A separate loopback check used a zero-valued, key-only rank-16 adapter
across 36 layers. With calibration off, the `/props` weight estimate
rose by 20,054,016 bytes both at scale one and with
`--lora-init-without-apply`. The two servers and the base model returned
the same four greedy tokens.

## Mixed prompt calibration under the startup deadline

On the M2 Pro with Go 1.27.5, the 256-row standalone prefill median
took about one second per sample on both Qwen checkpoints. At
`83ff5ea45`, the remaining budget could not cover three warm-ups and
nine timed mixed steps of that width. The partial series was discarded.
When the full mixed series cannot fit, the probe now estimates how many
prompt rows can run alongside one decoding stream, starting at the
scheduler's 32-row default and halving as needed. The standalone and
mixed results retain their actual widths.

The runs used the Q4_K_M checkpoints from Step 0, default settings and
a temporary cache directory. Times below cover the calibration grid and
the median of three cached planning calls in separate processes. The
planning calls include the host probe, model profile and cache lookup.

| Model | Prior grid | Prior mixed step | Revised grid | Revised mixed step | Cached planning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 18.62 s | missing | 18.32 s | 165.07 ms at 32 rows | 8.13 ms |
| Qwen3-8B | 18.13 s | missing | 17.82 s | 177.84 ms at 32 rows | 5.79 ms |

Each set of three cached planning calls returned identical plan JSON
at a constant host budget. A separate Qwen3.5-9B loopback replay reached
`/props` in 19.23 seconds on the first launch, then 149.8–169.1 ms for
three complete cached launches. All four requests returned the same
eight greedy tokens. The live KV pool varied from 186,272 to 203,232
tokens across the cache hits as available memory changed. The cache
stores timings and the planner checks memory again on every launch.

## Reclaiming the temporary decoder's zeroed buffers

On M2 Pro with Go 1.27.5, the Metal device still reported several
gigabytes allocated after closing the temporary calibration decoder.
The table reports process-wide Metal allocation in bytes immediately
after close, using the Step 0 Q4_K_M checkpoints. Each trace began at
409,600 bytes. The values were unchanged 1.5 seconds after close.

| Model | Baseline 4d2ead5e4 | Local autorelease pool |
| --- | ---: | ---: |
| Qwen3.5-9B | 3,672,064,000 | 14,155,776 |
| Qwen3-8B | 2,656,567,296 | 13,631,488 |

Reading the Metal buffer's contents to zero it can extend the buffer
lifetime to the surrounding autorelease pool. A local pool drains that
temporary reference while the Go handle retains ownership. Reverting
this change left the 8 MiB regression fixture allocated after explicit
release in three of three runs.

The macOS host-memory reading can lag the Metal counter. On Qwen3.5-9B,
available host memory rose from 10.30 GB at close to 14.20 GB one second
later. After fresh calibration, the planner now rechecks a smaller fit
in 250 ms intervals while the calibration budget permits. It uses the
latest sample and keeps the existing bounded retries for a failed fit.

A separate Qwen3.5-9B loopback replay with an isolated cache measured
18.94 seconds of calibration and 20.49 seconds from launch to the first
successful `/props` response. Three cached launches took 160–166 ms.
All four produced the same eight greedy tokens and selected 16 slots.
The cached KV capacities ranged from 163,168 to 180,576 tokens as host
memory changed. A separate busy-GPU launch reported a provisional plan
and wrote no calibration record.

## Adaptive prompt lookup on Qwen3-8B (#1928)

On an M2 Pro with Go 1.27.5, compare c044036ab with the lookup change
on 473077898. Run `go test ./nlp -run '^$' -bench '^BenchmarkLookupLongHistory$' -benchtime 300ms`
with the same benchmark on both revisions. Medians of three interleaved
runs for 131,072 tokens, an eight-token window and a 24-token draft:

| Match | Before (µs) | After (µs) |
|---|---:|---:|
| None | 924.8 | 77.2 |
| Bigram | 751.8 | 77.1 |
| Eight tokens | 57.9 | 38.7 |

For Qwen3-8B-Q4_K_M on Metal, use one slot, context 1024, calibration
off and temperature zero. In a short reasoning chat, toggle prompt
caching, speculation and streaming independently. Previously the two
cache-plus-speculation runs generated 405 tokens with 8 accepted and
82–83 rejected draft tokens. The other six generated 304 tokens.
With the new gate all eight generated 304 tokens with the same reasoning
digest and correct answer, without draft verification. Different output
lengths prevent a direct throughput comparison.

With reasoning and caching off, asking for a verbatim copy of 18 Go
functions still yielded the same 192-token output digest in three runs.
The new gate accepted 178 predictions per run (previously 178–180).
Median wall time was 2.595 s versus 2.596 s before. These two prompts
do not establish equivalence for other inputs or models.

## Stable automatic KV capacity across cached starts (#1928)

On the M2 Pro with Go 1.27.5, three cached Qwen3.5-9B loopback starts
at 2ae335913 returned 261,664, 255,936 and 254,336 tokens of context
from the same calibration. Rounding down to 256 MiB boundaries alone
still produced two plans when host availability changed by 0.69 GiB.

The calibrated plan now records the automatic pool size. Each start
fits the live memory budget first. The prior pool is eligible only
when it still fits, growth is at most 1 GiB and one sixth of the prior
pool, and the current fit would not unlock a full trained context.
Explicit pool, context and fit constraints bypass this preference.
The startup header still prints live counters. The automatic plan
reports the selected KV budget and host margin.

The following measurements used isolated cache directories. Each model
had four cache hits and four interleaved calibration-off runs in fresh
processes. Times cover planning after opening the GGUF and tokenizer,
including host probing and cache lookup. All four cached plan JSON
objects matched per model.

| Checkpoint | Median off | Median hit | Added time | Context per request |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B Q4_K_M | 2.11 ms | 8.26 ms | 6.15 ms | 223,424 |
| Qwen3-8B Q4_K_M | 1.40 ms | 5.10 ms | 3.70 ms | 40,960 |

In a separate loopback trial the 9B calibration took 18.34 s. The full
launch through the first successful HTTP response took 20.45 s.
Available memory dropped from 16.29 to 14.14 GiB on the first restart,
so the live check reduced capacity from 223,072 to 152,576 tokens.
The next two cache hits restored 223,072. In an 8B trial with less
memory, all three cached starts returned identical properties at 37,536
tokens. The planner allowed 40,960 again once the full context fit.
The eight-token greedy output was identical across all four launches
within each trial.

### Dense Metal cache-only prefill

A dense cache-only pass still records each layer's keys and values.
With paged KV it now skips the final attention reduction and feed-forward
network. With contiguous KV it skips the final feed-forward network.
Predicting passes and hidden-state captures retain the full computation.

On the same M2 Pro, an isolated Qwen3-8B Q4_K_M decoder alternated the
full and cache-only final layer in one process. Both arms appended the
same token IDs without a vocabulary projection. Timing ended before
scoring a subsequent token. Its entire float32 logit vector matched bit
for bit across arms. The table excludes one warm-up pair per length.

| Input tokens | Pairs | Full final layer | Optimized | Median paired throughput gain |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 6 | 120.19 ms | 117.63 ms | 2.28% |
| 512 | 6 | 1,472.90 ms | 1,429.92 ms | 2.98% |
| 2,048 | 3 | 6,275.17 ms | 6,098.27 ms | 2.97% |

Before the final-layer change, the server accepted three simultaneous
Qwen3-8B HTTP requests without context or parallelism flags. Each
contained 40,959 input tokens and requested one
output token. No prompt tokens were reused. The 59,104-token shared pool
held one full request at a time. All returned HTTP 200 after 320.42,
640.59 and 960.45 s, with no change to the system pageout or swapout
counters.

### Incomplete standalone prefill measurements

The next Qwen3-8B startup measured only 256 rows in the calibration
window. With the cache-only optimization, this plan also completed
three concurrent requests of 40,960 tokens without pageouts or swapouts.
They finished after 341.96, 683.64 and 1,025.21 s. The previous run
used 512 rows, so those two runs do not isolate the cache-only change.

Using the same optimized decoder and alternating just the chunk width
gave these results over three pairs per length after one warm-up pair:

| Input tokens | 256-row median | 512-row median | Median paired throughput gain |
| ---: | ---: | ---: | ---: |
| 1,024 | 3.804 s | 2.924 s | 30.02% |
| 2,048 | 7.873 s | 6.098 s | 29.09% |

A single 256-row timing cannot establish that it beats 512. The planner
therefore checks whether the 512-row default can retain the same context
and slots on M2 Pro with non-routed paged models. It keeps the measured
choice if another standalone width was measured, an explicit batch size
was supplied, or the extra scratch would reduce the selected context.
Changing chunk widths changed the logit values in this test, although
the greedy prediction matched at both lengths.

For 1,024 and 2,048 input tokens the relative L2 differences between
the 256- and 512-row logit vectors were 0.0461% and 0.0578% on 8B,
and 0.0611% and 0.0751% on 9B. Both widths picked the same next
token in all four cases. Other prompts can change near a tie.

The final automatic 8B launch measured only 256 rows, selected 512,
retained 19 slots and a 40,960-token context, and finished one full
request in 312.37 s with no pageouts or swapouts. Three later cache
hits reported 40,960, 36,800 and 36,160 tokens as available memory
fell from 14.72 to 13.03 GiB. The last two used 256 rows to preserve
capacity. All three returned the same eight greedy tokens. Stable
plans across changing memory pressure and the other model sweeps
remain open in #1928.

### Serving warmup and time to first text (#1877)

On M2 Pro with Go 1.27.5, fresh llama.go processes alternated the default
one-token warmup and `--no-warmup` with `--calibrate off -np 1 -c 2048`.
The loopback client polled health every 5 ms, checked metrics, then streamed
eight greedy tokens for “The capital of France is” with prompt reuse off.
Readiness starts at process launch. First text starts at request submission
and ends at the first nonempty text event. Times are medians in milliseconds.

| Q4_K_M model | Pairs | Ready, off | Ready, on | First text, off | First text, on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 4 | 87.84 | 148.49 | 107.04 | 73.86 |
| Qwen3.5-9B | 3 | 96.57 | 160.98 | 101.17 | 84.24 |

All outputs matched within each model. Warmup reduced the first client's
wait but increased total time from launch to first text. In a separate
alternating trial a two-token prefill added 21.20 and 11.87 ms to readiness
over one decode step, saving only 2.27 and 0.82 ms at first text. The
default uses one step. These trials did not measure steady-state throughput.

### Mapped Q4_K and Q6_K prefill with float32 accumulation (#1877, #1928)

On the M2 Pro, the short projection kernel can keep its half inputs
and accumulate directly into float32 matrix fragments. This avoids
rounding each eight-term dot and the final output to binary16. The
decoder uses this for multiple token tiles. One-tile, grouped QKV and
ordinary cached projections retain their existing rounding.

In the Qwen3 YaRN fixture (factor 4, original context 16), four sequences
appended 33, 32, 31 and 30 tokens before the next decode. The maximum
absolute logit difference against the CPU reference dropped from 0.00928
to 0.00673. All four greedy token IDs matched for both contiguous and paged
KV. The existing per-logit tolerance is unchanged.

Qwen3-8B Q4_K_M measurements on Go 1.27.5 used four alternating process
pairs against d1573376b. Each cache-only append forked a 512-token paged
prefix. Each process discarded two warm-ups and timed four appends per
length. Times are medians of process medians. Gains are median paired
throughput changes. These measurements exclude the vocabulary projection.

| Appended tokens | Previous ms | Float accumulation ms | Gain |
| ---: | ---: | ---: | ---: |
| 32 | 124.48 | 119.31 | 4.37% |
| 48 | 200.82 | 192.66 | 4.23% |
| 126 | 495.56 | 472.48 | 4.86% |

The unchanged eight-token control varied by 1.18%. Different accumulation
can change the chosen token when two scores are close.

For a separate Qwen3-8B quality check, the next decode consumed token 113
after appends of 8, 16, 32, 48 and 126 tokens. All 151,936 logits were
finite for every length. The greedy token matched in all five pairs.
Relative L2 differences were 0%, 0.0098%, 0.0336%, 0.0727% and 0.0152%.

### Sharing packed activations across Metal projection slices (#1928)

On M2 Pro, the mapped short Q4_K and Q6_K projection path packs the
activation matrix once for 57–64 and 121–128 rows. Each workgroup still
computes two eight-row tiles. With 126 appended tokens on Qwen3-8B,
the profiler counted 248 packing dispatches, down from 910. The wider
buffer needs up to 128 rows of half inputs instead of 32. The 96-row
experiment lost 0.69% on 8B, so that width keeps the previous path.

Against bdf5601d0 with Go 1.27.5, three alternating process pairs per
Q4_K_M model forked a 512-token paged prefix into a second slot. The
client timed three cache-only appends after two warm-ups per length,
excluding vocabulary projection. Processes started below 5% GPU use.
Runs overlapping other detected inference jobs were repeated. Times are
medians of process medians, with median paired throughput gains.

| Model | Appended tokens | Previous ms | Shared pack ms | Gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 64 | 237.04 | 227.82 | 4.00% |
| Qwen3-8B | 126 | 471.29 | 441.90 | 6.66% |
| Qwen3.5-9B | 64 | 237.95 | 232.24 | 2.48% |
| Qwen3.5-9B | 126 | 512.47 | 493.06 | 3.97% |

Control lengths 24, 32, 48 and 96 varied by less than 1% in the final
comparison. After 57, 64, 96, 121, 126, 127 and 128 tokens, the complete
next-token logit vectors matched the baseline bit for bit on both models.
These timings exclude first-use pipeline compilation.

### Overlapping single-stream paged Metal decode (#1928)

While Metal executes the current token, the host records the next token's
layers through final normalization. The output projection waits until the
caller supplies its logit buffer. Each 32-token KV page ends the lookahead.
A page-table update or a change of sequence or batch invalidates staged
work. At this revision LoRA and MTP kept the synchronous batch path.

On the 19-core M2 Pro with Go 1.27.5, one active sequence occupied a
16-slot decoder with a 4,096-token paged pool. Each run used a 128-token
prompt, eight warm-up tokens and 64 timed tokens. After discarding one
warm-up pair, four pairs alternated synchronous and overlapped recording
on the same decoder. These Q4_K_M results show median tokens/s and the
median paired throughput change. Token IDs and final float32 logits
matched exactly in every run.

| Model | Synchronous | Overlapped | Gain |
| --- | ---: | ---: | ---: |
| Qwen3-8B | 32.08 | 33.89 | 5.54% |
| Qwen3.5-9B | 30.12 | 31.09 | 3.21% |
| Qwen3.5-2B | 96.83 | 103.00 | 6.40% |

One 9B pair slowed from 30.14 to 28.85 tok/s. The other three improved.
A separate test requested independently owned logits on every step and
selected the maximum on the GPU. Its median paired gains were 5.75%,
5.67% and 5.98% respectively.

Three alternating loopback server pairs compared b58bfb1c6 with this
change on Qwen3-8B using `--calibrate off -np 16 -c 8192`. Each process
warmed up with 12 tokens, then answered the same Python coding prompt
with prompt caching disabled. All nine pairs returned identical 96-token
answers within each mode. Rates include prompt processing and HTTP time.

| Request | Previous tok/s | Overlapped tok/s | Paired gain |
| --- | ---: | ---: | ---: |
| Greedy, speculation off | 31.52 | 33.03 | 4.73% |
| Temperature 0.6, seed 123, speculation off | 30.93 | 32.43 | 4.72% |
| Greedy, automatic speculation | 31.75 | 33.05 | 4.10% |

### Overlapping paged batches and LoRA decode (#1868, #1928)

At f65489e43 the decoder staged the next hidden-state computation for an
ordered paged batch. Every row had to stay inside its current KV page. Slot
release, a change of row order, position or batch size, and a pending
page-table upload invalidated that work. MTP and multi-row contiguous batches still
use synchronous recording. LoRA masks stay on the device while the
ordered scales match. A failed upload invalidates the entire mask set.

On M2 Pro with Go 1.27.5, four alternating process pairs compared
80f4a918f with the new path on Qwen3-4B-Instruct-2507 Q4_K_M. Both
loaded three synthetic rank-16 adapters covering all seven attention
and feed-forward projections. Each sequence started with 128 prompt
tokens and six warm-up steps before 34 timed greedy steps. The active
single stream used adapter one. The active 16-stream batch repeated
adapters one, two, three and base in that order. All generated IDs and
the final logit vectors matched bit for bit. Rates are median total
tokens/s. Gains are the median of paired throughput changes.

| Streams | Adapter mix | Previous | Overlapped | Gain |
| ---: | --- | ---: | ---: | ---: |
| 1 | Disabled | 50.68 | 54.01 | 6.51% |
| 1 | Active | 38.34 | 41.86 | 8.99% |
| 16 | Disabled | 339.28 | 351.04 | 3.47% |
| 16 | Mixed | 291.69 | 304.45 | 4.31% |

Repeated preparation of an unchanged 16-row mixed mask fell from
2,619 to 77 ns per call and from one allocation to zero. Reusing the
mask without overlapping multi-row recording changed mixed throughput
by −0.01% in a separate four-pair run.

On Qwen3.5-9B Q4_K_M without adapters, the same decoder alternated
synchronous and overlapped recording at 2, 8 and 16 streams. After one
warm-up pair, three pairs with four warm-up steps and 32 timed steps
gave median paired gains of 3.65%, 4.00% and 3.91% respectively.
The generated IDs and final logits matched at each width.

Three additional alternating process pairs on the new build measured
304.55 tok/s mixed versus 349.78 tok/s with no adapters loaded at 16
streams. Median paired retention was 87.16%, above the 85% target in
#1868. At one stream the corresponding retention was 77.15%. This is
single-device evidence only.

### Staggered decode across KV page boundaries (#1928)

Metal records the KV slab addresses when preparing commands, then reads
the shared page table when executing them. The decoder can now prepare
a step across a page boundary before it knows the physical page number.
The next call reserves pages and uploads any changed mappings before
submission. Pool growth invalidates staged commands because the new
slabs were absent when the commands were recorded. A refused reservation
leaves the sequence position unchanged.

On the M2 Pro with Go 1.27.5, four alternating process pairs per Q4_K_M
checkpoint compared f65489e43 with this change. Each process used 16
streams, a 512-token context and an 8,192-token shared pool. The aligned
case used 32 prompt tokens per stream. The staggered case used 32, 34,
…, 62 tokens. After eight warm-up steps, 32 timed greedy steps crossed
one page boundary per stream. Rates are median total tokens/s. Changes
are medians of paired throughput changes.

| Checkpoint | Prompts | Previous | Updated | Change |
| --- | --- | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | Aligned | 366.42 | 366.41 | −0.03% |
| Qwen3-4B-Instruct-2507 | Staggered | 357.44 | 363.27 | +1.63% |
| Qwen3.5-9B | Aligned | 176.61 | 176.57 | −0.05% |
| Qwen3.5-9B | Staggered | 172.17 | 175.82 | +2.15% |

The staggered batches had a prepared command at 32 of 32 timed steps,
up from 16. Aligned batches went from 31 to 32. The complete generated
token sequences and final float32 logits matched bit for bit in all
16 comparisons. This measures a fixed batch with unequal prompt lengths.

### Host cost of recording paged attention (#1928)

The Metal recorder reuses Go storage for the K/V handles. For up to 64
slab pairs, Metal copies the GPU addresses into each dispatch using
`setBytes`. Larger pools retain a shared address buffer per layer. Tests
compare compact and tiled attention across reordered slabs, including
the last address in both 64- and 65-pair tables.

On M2 Pro with Go 1.27.5, six alternating fresh-process pairs compared
1602daa71 with this change. `BenchmarkRecordPagedAttention` recorded 32
layers per iteration, with 1,000 iterations per process. Median recording
time fell from 127.75 to 42.97 µs, and Go allocations fell from 32 to
zero. This benchmark discards the command buffer without GPU execution.

Four alternating Qwen3-4B-Instruct-2507 Q4_K_M process pairs measured
process user plus system CPU time during 64 greedy steps after 16 warm-ups.
Each step ran inside the decoder's resource scope. Medians include the
test driver's token handling. Changes are medians of paired differences
as a percentage of baseline.

| Streams | CPU µs/step before | CPU µs/step after | CPU change | Go allocations/step before → after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,312 | 1,076 | −18.39% | 41.14 → 5.15 |
| 16 | 1,409 | 1,204 | −14.20% | 41.28 → 5.27 |

In a separate replay of the aligned and staggered 16-stream cases above,
paired throughput changes were −0.29% and −0.09% on Qwen3-4B and +0.10%
and +0.18% on Qwen3.5-9B. All 16 pairs matched in generated token IDs and
final float32 logits. The measured benefit is lower CPU use at essentially
unchanged throughput.

### Single-stream top-k sampling on Metal (#1928)

For an unmasked, penalty-free row, the scheduler can read the highest
k + 1 scores from shared Metal memory. The extra score detects cutoff
ties before the sampler consumes a random draw. Candidates return to
token-ID order for seeded sampling. ARM64 compares 16 unadjusted logits
at a time and skips blocks that cannot improve the heap. Earlier IDs
win ties. At this revision the existing paths still handled constrained requests,
scores, penalties, ambiguous cutoffs and multi-row draws.

Four alternating loopback process pairs per Q4_K_M model compared
45e155a58 with the new implementation on M2 Pro using Go 1.27.5.
Each server used `--calibrate off -np 16 -c 8192`, warmed up with 12
tokens and answered the same Python coding prompt with seed 123, no
prompt reuse and speculation disabled. All 24 paired replies matched
byte for byte at 96 tokens. Rates include prompt processing and HTTP
time. Gains are median paired throughput changes.

| Model | Temperature | Previous tok/s | Updated tok/s | Gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 0.8 (default) | 32.55 | 33.07 | 1.60% |
| Qwen3-8B | 0.6 | 32.56 | 33.03 | 1.06% |
| Qwen3.5-9B | 0.8 (default) | 29.22 | 30.28 | 3.67% |
| Qwen3.5-9B | 0.6 | 29.22 | 30.27 | 3.70% |

Greedy controls stayed within 0.01%. On synthetic logits,
`BenchmarkMetalSingleRowSampling` with top-k 40, top-p 0.95 and min-p
0.05 fell from 3,555 to 23 µs at 151,936 entries and from 5,622 to
29 µs at 248,320 entries (five alternating process pairs, 300 ms per
benchmark). This isolates the draw from model execution. The benchmark
used four Go allocations per draw instead of two, with 96 bytes per
draw. It uses the library default of zero for disabled top-n-sigma.
The CLI uses −1, which previously took the full host path.

### Sampling scratch reuse (#1928)

Returning a slice directly to a sync.Pool boxed its header on every
draw. The sampler now pools pointers to the slices and uses the output
as temporary storage for scaled logits. Public `Dist` results remain
caller-owned. Pool misses and larger inputs can still allocate.

Five alternating fresh-process pairs on M2 Pro with Go 1.27.5 compared
497b62ff1 with this change. Each benchmark ran for 300 ms with allocation
reporting. Values are medians per draw.

| Benchmark | Before | Updated | Go allocations before → after |
| --- | ---: | ---: | ---: |
| 41-score shortlist | 987 ns | 945 ns | 4 → 0 |
| Typical sampling, 256 scores | 4.837 µs | 4.848 µs | 6 → 0 |
| CPU sampling, 151,936 scores | 336.31 µs | 336.00 µs | 1 → 0 |
| Metal sampling, 151,936 scores | 22.47 µs | 22.30 µs | 4 → 0 |
| Metal sampling, 248,320 scores | 27.82 µs | 27.92 µs | 4 → 0 |

The allocation reduction is consistent. Timings outside the shortlist
changed by less than 1%. A separate replay across five filter settings
and seven input sizes matched all 35 distributions and 560 seeded draws
bit for bit. These measurements exclude decoder execution.

### Batched top-k sampling on Metal (#1928)

For eligible rows, a single native call selects candidate scores from
shared memory. The scheduler checks all rows before drawing any tokens.
A batch with a bias, active penalties, guided sampling, log probabilities
or an unresolved cutoff tie falls back without advancing any sampler.
Multi-row selection keeps up to eight scores beyond the largest requested
k, capped at 256 candidates or the vocabulary size. With only one extra
score, four-stream Qwen3-4B took the fast path on 18 of 32 measured steps.
With eight extra scores it used the fast path on all 32.

Three alternating process pairs per Q4_K_M model compared 9c31ad63b's
sampling path with the new implementation on M2 Pro and Go 1.27.5.
Each stream had a 32-token prompt, eight warm-up draws and 32 timed
draws with temperature 0.8 applied last, top-k 40, top-p 0.95 and
min-p 0.05. Seeds were 123 plus the row index. The model ran with a
paged KV pool and no speculation. Rates are median total tokens/s and
gains are median paired changes.

| Model | Streams | Previous | Updated | Gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 4 | 142.99 | 151.21 | 5.94% |
| Qwen3-4B-Instruct-2507 | 16 | 317.51 | 356.18 | 12.34% |
| Qwen3.5-9B | 4 | 72.43 | 76.55 | 5.46% |
| Qwen3.5-9B | 16 | 156.74 | 172.65 | 10.12% |

Generated IDs and final float32 logits matched bit for bit in all 12
comparisons. Four more alternating server pairs on Qwen3-4B used
`--calibrate off -np 16 -c 8192`. After a 12-token warm-up, 16 simultaneous
loopback requests asked for 64 tokens each on a Python coding prompt,
with distinct seeds and prompt reuse disabled. All 64 responses matched
their baseline text and token counts. Median total throughput including
prefill and HTTP rose from 254.15 to 276.38 tok/s (+8.88% paired).

Five alternating process pairs of `BenchmarkMetalBatchSampling` with
151,936 synthetic scores per row measured 1,606 → 117 µs at four rows
and 6,471 → 519 µs at 16 rows. The single-row control measured
23.05 → 23.22 µs. These timings isolate sampling from model execution.

### Mixed greedy and top-k sampling on Metal (#1928)

Compared with c55a03f6c, greedy rows now use argmax in the same call
that selects top-k candidates for sampled rows. All sampled cutoffs
must pass before the first random draw. A tie beyond the candidate
buffer still sends the whole batch to the regular sampler.

We repeated the preceding M2 Pro Q4_K_M decode benchmark with Go 1.27.5,
using greedy decoding for even-numbered rows (starting at zero) and the
same seeded sampler for odd rows. Generated token IDs and final float32
logits matched bit for bit across all 12 comparisons. Rates are median
total tokens/s over three alternating process pairs per model.

| Model | Streams | Previous | Updated | Paired gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 4 | 142.69 | 151.52 | 6.19% |
| Qwen3-4B-Instruct-2507 | 16 | 332.84 | 357.34 | 7.59% |
| Qwen3.5-9B | 4 | 73.17 | 76.53 | 4.59% |
| Qwen3.5-9B | 16 | 163.99 | 172.79 | 5.29% |

Repeating the 16-request Qwen3-4B loopback benchmark with temperature
zero on half the requests gave 263.36 → 276.15 total tokens/s including
prefill and HTTP (5.34% median paired gain). All 64 responses matched
the baseline text and token counts across four alternating server pairs.

### Short chat at a client cap of 16 (#1928)

On the M2 Pro, Go 1.27.5 at `47ad82d96` replayed the short workload
from the [serving sweep](perf-notes-serving-sweep.md) with the same
Qwen3.5-9B Q4_K_M checkpoint (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Transformers 5.27.1 sized the prompts with thinking disabled. Each
launch served a four-token warm-up followed by 64 requests with 128
input and 256 output tokens each. The Poisson trace used 32 arrivals/s
and seed 1867. Each server used a 22,528-token shared pool, a 9,216-token
request limit, 256 standalone prefill rows and automatic speculation.
The first three launches calibrated from scratch. The automatic repeat
used the calibration cache and observed serving timings.

| Parallel setting | Slots | Mixed rows | Completed | Output tok/s | Pooled ITL p50 | Median stream ITL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic (first) | 16 | 16 | 64/64 | 143.76 | 92.90 ms | 93.08 ms |
| Explicit 16 | 16 | 32 | 64/64 | 149.68 | 92.71 ms | 92.71 ms |
| Explicit 8 | 8 | 32 | 64/64 | 126.63 | 54.89 ms | 54.86 ms |
| Automatic (repeat) | 16 | 16 | 64/64 | 144.17 | 92.52 ms | 92.80 ms |

The first automatic run reached 96.04% of the faster fixed setting.
The repeat reached 96.32%. Both automatic runs met
the balanced 100 ms median stream target. Each stream contributes one
median of its SSE event gaps. Pooled p50 gives each gap equal weight.
All 64 streams per run had measurable gaps. The table follows run order.
The first automatic run overlapped a checkpoint checksum calculation,
so we repeated it without that load. Host memory availability also changed.
The two fixed widths were measured once each. This checks a single
workload and client cap, including the planner’s mixed chunk choice.

### Short chat at client caps 4, 8 and 64 (#1928)

At `3fe779844`, we repeated the preceding M2 Pro Qwen3.5-9B Q4_K_M
trace with Go 1.27.5, Transformers 5.27.1 and the same checkpoint,
request settings and KV budget. Each server used a 32-row mixed
prompt chunk. Every arm completed all 64 requests with 128 input and
256 output tokens each. GPU utilization was below 5% before each
launch and timed trace. Rows follow run order, with one run per setting.

| Clients | Parallel setting | Slots | Output tok/s | Median stream ITL |
| ---: | --- | ---: | ---: | ---: |
| 64 | Automatic | 16 | 149.94 | 92.81 ms |
| 64 | Explicit 16 | 16 | 149.76 | 92.76 ms |
| 64 | Explicit 32 | 32 | 168.91 | 164.19 ms |
| 64 | Explicit 64 | 64 | 177.66 | 301.13 ms |
| 8 | Explicit 8 | 8 | 126.33 | 54.84 ms |
| 8 | Automatic | 16 | 126.23 | 54.83 ms |
| 8 | Explicit 16 | 16 | 126.38 | 54.87 ms |
| 4 | Automatic | 16 | 68.49 | 52.31 ms |
| 4 | Explicit 4 | 4 | 68.65 | 52.30 ms |
| 4 | Explicit 8 | 8 | 68.55 | 52.37 ms |

Automatic admission retained 99.76% and 99.88% of the fastest tested
fixed throughput at caps 4 and 8. At 64 clients it retained 84.39%,
below the 95% target. The two faster fixed widths exceeded the
balanced 100 ms median gap limit. The automatic plan stayed within
that limit at all three caps.

### Reusing short recurrent prefixes after a live fork (#1928)

When concurrent prompts share a complete block before the first
512-token checkpoint, the scheduler now saves the recurrent state at
the fork. Later requests can restore it after the original requests
finish. This uses the existing bounded checkpoint cache. A regression
with a new private suffix restored 64 tokens instead of zero and matched
cold logits within the test tolerance for paged and contiguous Qwen KV.

One additional 64-client pair on the same short trace compared the
checkpoint change with an otherwise identical build including LoRA
isolation. Both chose 16 slots and a 32-row mixed chunk. Each emitted
16,384 tokens across 64 successful requests. The checkpoint build ran
first. Prefill counts are the last server metrics sample after admission,
including the warm-up.

| Build | Physical prefill tokens | Reused tokens | Output tok/s | Median stream ITL |
| --- | ---: | ---: | ---: | ---: |
| With fork checkpoint | 2,303 | 5,952 | 156.40 | 92.36 ms |
| Without fork checkpoint | 3,167 | 5,088 | 150.12 | 92.67 ms |

Throughput rose 4.18% in this pair. The new result reaches 88.03% of
the earlier 64-slot rate. The 95% target remains open.

### Q4_K byte pairs in Metal projections (#1928)

After masking the two nibbles in a packed word, the shader reads its
two bytes as a vector to form the matrix fragment. The scale, minimum,
activation packing and accumulation order are unchanged.

Three alternating process pairs per Q4_K_M model compared this change
with `3be57897e` on M2 Pro using Go 1.27.5. Each paged sequence began
with 128 prompt tokens and eight warm-up steps before 32 timed greedy
decode steps. All token IDs and final float32 logits matched bit for
bit in the 12 comparisons. Rates are median total tokens/s. Changes
are the medians of paired throughput differences in percent.

| Model | Streams | Previous | Byte pairs | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 8 | 142.62 | 142.55 | −0.21% |
| Qwen3.5-9B | 16 | 171.79 | 177.06 | +2.86% |
| Qwen3-8B | 8 | 172.41 | 172.15 | −0.16% |
| Qwen3-8B | 16 | 210.02 | 221.58 | +5.50% |

Two alternating automatic server pairs replayed the same 64-client
Qwen3.5-9B short trace as above using Transformers 5.27.1. Every launch
chose 16 slots and a 32-row mixed chunk. Median total output rose from
156.19 to 162.47 tok/s (+4.02% paired) and the median per-stream gap
fell from 92.58 to 88.54 ms. A separate updated server with 64 fixed
slots delivered 179.11 tok/s at 298.36 ms. Automatic serving retained
90.71% of that rate, below the 95% target.

Each automatic pair matched 63 of 64 response text hashes. Request
39 differed between builds in both pairs, but matched when run alone.
Request 9 varied between repeats of the same build. All requests
completed with 128 input and 256 output tokens. These HTTP results
do not establish identical output under concurrent scheduling.

For 4,096 × 4,096 Q4_K projections, every output bit matched at
all 127 widths from 2 through 128 rows. A separate one-hot test
checked adjacent values in all eight bands against CPU dequantization
and failed when the two bytes were deliberately reversed.

With request order held fixed, replaying jobs 33–48 as one paged
batch produced identical IDs for all 4,096 generated tokens and
bit-identical final float32 logits. This includes job 39. The cause
of the concurrent HTTP difference remains unresolved.

### Replaying request 39 and changing active width (#1928)

We traced the 64-client short workload with both versions of the Q4_K
shader from #2109. All 64 text hashes matched on this replay. Request
39 reused 96 tokens, appended 31 and sampled from the last prompt token.
It ran at widths 15 and 16. The row positions and all 256 emitted IDs
matched between builds.

We then held the recorded row positions and widths fixed in a paged
decoder. With either shader, processing 127 tokens in one prompt pass
reproduced one historical text hash. Processing 96 tokens, sharing the
committed pages and recurrent state, then appending 31 tokens reproduced
the other. The first different choice was token 45. Splitting the first
96 tokens into 32 + 32 + 32 or 64 + 32 gave the same result as 96 + 31.
These tests show that prompt processing can produce both responses.
The earlier runs lack the prefix creation trace needed to identify the
exact cause in those runs.

Separately, mapped projections changed arithmetic across eight rows.
The M2 Pro now uses float32 accumulation for single-tile Q4_K and Q6_K
as well as wider batches. Eligible mapped Q5_K projections at 3–8 rows
use the same half inputs and float32 accumulation as at 9–16 rows.
Ordinary Q5_K projections retain their one-tile float inputs.

We fed the same 127-token prefill and subsequent input tokens from
request 39 to Qwen3.5-9B Q4_K_M at 4, 8 and 16 streams. Each step used
the recorded token so a different choice could not change later inputs.
The table compares the first stream against the 16-stream logits across
256 steps. Both smaller widths gave the same measurements.

| M2 Pro projection policy | Matching greedy choices | Relative L2 error | Max absolute error |
| --- | ---: | ---: | ---: |
| `1eb2d7376` | 255/256 | 0.09318% | 0.14731 |
| Float32 accumulation for Q4_K and Q6_K | 255/256 | 0.05591% | 0.10685 |
| Also align Q5_K inputs | 256/256 | 0.04638% | 0.06142 |

The model logits still differ across widths. The projection regression
checks exact output bits against 32 rows for the affected formats,
including ragged output columns and both sides of the tile boundary.

Three alternating process pairs per Q4_K_M model compared the complete
change with `1eb2d7376` on M2 Pro and Go 1.27.5. Each paged stream
started with 32 prompt tokens and eight warm-up steps before 32 timed
greedy steps. Rates are median total tokens/s and changes are median
paired gains. The 16-stream controls matched token IDs and final logits
bit for bit. Smaller batches can change their choices with the new
rounding policy.

| Model | Streams | Previous | Updated | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 4 | 76.79 | 78.19 | +1.78% |
| Qwen3.5-9B | 8 | 145.86 | 148.41 | +1.70% |
| Qwen3.5-9B | 16 | 182.38 | 182.31 | −0.15% |
| Qwen3-8B | 4 | 89.26 | 89.26 | −0.04% |
| Qwen3-8B | 8 | 176.32 | 176.68 | +0.21% |
| Qwen3-8B | 16 | 228.16 | 228.00 | −0.13% |

One traced short-chat replay per build and client cap used the
Qwen3.5-9B checkpoint above, Transformers 5.27.1, 16 automatic slots,
a 22,528-token shared pool and a 32-row mixed prompt chunk. Each run
completed all 64 requests with 256 output tokens each.

| Clients | Previous tok/s | Updated tok/s | Previous median stream ITL | Updated median stream ITL |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 132.03 | 133.98 | 55.21 ms | 53.89 ms |
| 64 | 161.33 | 162.28 | 88.92 ms | 88.60 ms |

At eight clients, 19 response text hashes changed between builds.
At 64 clients, one changed. Comparing the two client caps within each
build, agreement rose from 47/64 to 61/64. Requests 23, 39 and 41 still
differed across caps in the updated build. This measures consistency,
not answer quality. Scheduling and prompt chunking can vary across runs.

### Separate draft model on M2 Pro (#1877)

The server reserves one draft slot within the Metal budget. Drafting
only runs for a lone eligible request. The Qwen3-4B-Instruct-2507
Q4_K_M draft reservation was 2.82 GiB at 2,048 context tokens. The
target was Qwen3-8B Q4_K_M. With a nonzero probability threshold the
Metal path reads the ten highest logits directly from shared storage.
At 0.1, the initial PR and the revised server agreed on all generated
text and accepted and rejected token counts.

Go 1.27.5 and llama.cpp b13357 (4530d1c83) ran separately with one
slot, full Metal offload, a 2,048-token context and no prompt cache
reuse. Each launch began below 5% GPU utilization, warmed up with 12
tokens and served three greedy completions of 96 tokens each (Python
primes, Go Fibonacci and library delivery advice). Rates divide all
288 generated tokens by total loopback request time, including prefill.
Each setting was measured once.

| Mode | GoAI tok/s | llama.cpp tok/s |
| --- | ---: | ---: |
| No draft | 32.12 | 28.77 |
| Draft up to three, default probability floor | 23.74 | 19.85 |
| Draft up to three, probability floor 0.1 | 23.48 | 19.41 |

The 4B draft slowed both servers on these prompts. GoAI matched its
own undrafted text on all three prompts and llama.cpp matched its own
on two. Across servers the undrafted text matched on two prompts and
drafted text on one. These are throughput observations on different
generated sequences.

### Context shifts during speculative decoding (#1877)

The scheduler now limits each speculative window to the remaining
context. A shift makes room for more output and resets the separate
draft sequence and prompt lookup state. A 16-token scheduler test
covers four shifts in a single request with both speculative modes.

On M2 Pro with Go 1.27.5, a counting prompt requested 400 greedy
tokens in a 256-token context. It used 23 input tokens on Qwen3-8B
and 24 on Qwen3.5-9B. Each run used one Metal slot,
a 12-token warm-up and no prompt cache reuse. Rates include prompt
processing and HTTP time for one request per configuration.

| Model | Server and mode | Output tok/s |
| --- | --- | ---: |
| Qwen3-8B Q4_K_M | GoAI, ordinary | 30.78 |
| Qwen3-8B Q4_K_M | GoAI, Qwen3-4B-Instruct-2507 Q4_K_M draft | 20.70 |
| Qwen3-8B Q4_K_M | GoAI, forced prompt lookup | 15.66 |
| Qwen3-8B Q4_K_M | llama.cpp b13357, ordinary | 32.71 |
| Qwen3.5-9B Q4_K_M | GoAI, ordinary | 28.53 |

All five requests ended at the requested length. All three GoAI
Qwen3-8B texts were identical. The llama.cpp text shared the first
618 characters. GoAI recomputes the shortened history, so a shifted
request can diverge from a server that rotates cached keys.

### Keeping the unchanged prefix across context shifts (#1877)

Attention-only Metal sequences now retain KV rows before the discarded
range and prefill only the moved suffix. If the boundary would overwrite
a shared or published page, replay begins at that page's start. The
scheduler still rebuilds recurrent state. Tests compare the shifted
token and logits with a fresh evaluation of the shortened history and
check that active peers and previously indexed pages remain intact.

On M2 Pro with Go 1.27.5, Qwen3-4B-Instruct-2507 Q4_K_M served a
192-token prompt about library deliveries with 192 greedy output tokens,
one slot, `--context-shift --keep 192 -c 256`, speculation disabled and
prompt reuse disabled. Each of five shifts dropped 31 tokens. Keeping
the first 192 positions reduced the prefill per shift from 224 rows
to 32. Three interleaved rounds per server used a 12-token warm-up.
We excluded attempts overlapping another inference server or GPU test.
Rates include prompt processing and HTTP time.

| Server | Median output tok/s |
| --- | ---: |
| GoAI at `67a1a502f` | 30.43 |
| GoAI retaining the unchanged prefix | 42.98 |
| llama.cpp b13358 (`08c00f2be`) | 51.17 |

Median paired GoAI throughput increased 41.39%. All six GoAI texts
matched. llama.cpp rotated cached keys and produced different text.
This workload deliberately retains a long prefix. With zero tokens
kept, the scheduler still recomputes the entire shortened history.

### Recurrent context shifts on Qwen3.5 (#1877)

A request that will need a shift can retain one private copy of its
recurrent state and convolution history at the last full 32-token page
inside the kept prefix. The snapshot counts against the existing
256 MiB checkpoint budget. It is never published for another request.
If a speculative step skips the boundary, the budget is exhausted or
restoration fails, the scheduler can rebuild the shortened history.

On M2 Pro with Go 1.27.5, Qwen3.5-9B Q4_K_M received the same library
delivery prompt as the preceding test. Its tokenizer counted 193 input
tokens. The server used one slot, a 256-token context, 192 retained
tokens, greedy generation and no cross-request prompt reuse or
speculation. Each run warmed up with 12 tokens. We excluded attempts
overlapping a separate inference server or GPU test.

| Build | Completed output tokens per request | Median output tok/s |
| --- | ---: | ---: |
| GoAI at `914a519df` | 192 | 16.89 |
| GoAI with private recurrent checkpoint | 192 | 24.78 |

The median paired gain over three alternating process pairs was 47.34%
including prompt processing and HTTP time. All six GoAI texts matched.
In all three llama.cpp b13358 runs the server reported that this
context did not support KV shifting and stopped after 63 tokens.
That shorter workload is excluded from the throughput comparison.

The regression shifts three times, then compares the next token and
logits with a fresh evaluation of the retained history. It covers
contiguous and paged state, a nonaligned keep length, and prompt reuse
on and off. Separate checks cover exhausted checkpoint space, private
state isolation and cleanup on sequence release, invalidation and close.

### Joint text and image memory planning (#1928)

On the M2 Pro with Go 1.27.5, Qwen3.5-2B Q4_K_M and its 637 MiB F16
projector, we opened a text decoder and measured the change in Metal
allocated bytes when opening the image engine and warming it on a small
image. Metal counts the two decoder mappings separately even when they
share physical file pages.

| Tokens per request | Additional Metal bytes |
| ---: | ---: |
| 4,096 | 2,009,579,520 |
| 32,768 | 2,360,786,944 |
| 65,536 | 2,763,440,128 |

The last two samples differ by exactly 12 KiB per additional token. The
planner reserves the projector file, one decoder with recurrent state,
up to 1,024 prefill rows and a separate F16 KV cache. This is a working
set estimate. Input-dependent image temporaries can also use the host
margin.

With one slot and calibration off, the usual margin retained all 262,144
tokens. With `--fit-target 11264`, the earlier build at b07c1f11e still
selected 262,144 tokens with 5.77 GiB available after the margin. The
joint plan had 5.79 GiB available and selected 97,002 tokens. It reserved
3.25 GiB for images and left 2.54 GiB for text, including a 97,024-token
page-rounded pool. Both configurations answered all six warm color
requests correctly. The exact context depends on live available memory.

### Long-context calibration in a single serving slot (#1928)

When the paged pool had no spare tokens beyond one request, a single
slot left the probe just 544 tokens. Its medians at 512 and 539 tokens
could differ by less than timing noise. In the 2B baseline the second
median was lower, so the fitted KV cost was zero. The temporary decoder
now has room for a 16,384-token midpoint and one page of padding when
the serving allocation permits it. The probe still releases its pages
before the serving decoder opens.

On the M2 Pro with Go 1.27.5, fresh Qwen3.5 Q4_K_M processes started
after three GPU samples below 5% utilization. An independent one-slot
paged decoder measured 4,096, 8,192, 12,288 and 24,576 resident tokens.
For each length we took the median of three runs of the usual three
warmups and nine timed decode steps. The table gives mean absolute
percentage error against those four medians and the time spent in the
calibration grid. Each fit used one cacheable run with an empty cache.

| Checkpoint and slots | Error at 39a0a92f6 | Revised error | Prior grid | Revised grid |
| --- | ---: | ---: | ---: | ---: |
| 2B, one | 36.12% | 2.78% | 13.41 s | 17.97 s |
| 9B, automatic | 3.34% | 3.55% | 19.03 s | 18.10 s |

The 2B run now measures the 1,024-row prompt as well. With an explicit
544-token context to hold the grid constant, the time fell from 12.44 s
to 10.08 s. The weight-cache comparison reuses the 256-row standalone
median when the probe decoder ran with expanded weights disabled.
The two tests of cached expansion retained the same 2,038,431,744 bytes.

Using each unrestricted 2B calibration cache in alternating process
order, six HTTP completions per build with 2,061 input tokens and four
greedy output tokens took 1.443 s median before and 1.391 s after.
Prompt reuse was disabled. The four-token prefixes matched. This short
output measures prompt processing and does not establish answer quality.

### Paired activation loads in paged Qwen decode (#1928)

For 9–16 mapped projection rows on M2 Pro, the packer puts the two
eight-row fragments for each lane next to one another. The Q4_K and
Q6_K kernels read both with one half4 load. The Q6_K paths also share
one byte-pair unpacker. Mixed QKV and other widths keep their prior
activation layout. We compared 4,096 × 4,096 projections against
`fc48f7e2d` for both formats at every width from 2 to 128. All 254
output hashes matched.

Go 1.27.5 ran three alternating process pairs per Step 0 checkpoint.
We verified the file hashes above. Each paged stream started with 32
prompt tokens and eight warmup steps before 32 timed greedy steps. All
18 comparisons matched the token IDs and final float32 logits bit for
bit. Rates are median total tokens/s. Changes are median paired gains.

| Checkpoint | Streams | Before | After | Change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 4 | 77.98 | 79.01 | +1.02% |
| Qwen3.5-9B | 8 | 148.80 | 150.33 | +1.03% |
| Qwen3.5-9B | 16 | 182.22 | 187.72 | +2.99% |
| Qwen3-8B | 4 | 89.28 | 90.59 | +1.45% |
| Qwen3-8B | 8 | 176.84 | 178.49 | +0.88% |
| Qwen3-8B | 16 | 227.80 | 236.26 | +3.72% |

One Qwen3.5-9B short HTTP trace per build used Transformers 5.27.1,
64 clients, 32 arrivals/s, seed 1867, a 22,528-token pool, a 9,216-token
request limit and a 256-row microbatch. All 64 requests completed with
128 input and 256 output tokens. Both automatic plans chose 16 slots
and 32 mixed prompt rows.

| Build and slots | Output tok/s | Median per-stream ITL |
| --- | ---: | ---: |
| fc48f7e2d automatic | 161.56 | 88.95 ms |
| Paired loads automatic | 166.08 | 86.38 ms |
| Paired loads, fixed 64 | 179.30 | 296.68 ms |

Automatic throughput was 92.63% of the fixed 64-slot result, short of
95%. Request 39 differed between the automatic runs. The fixed 64-slot
run matched all baseline text hashes. The controlled projection and
decode checks therefore do not imply identical concurrent HTTP output.

### Sharing projections during Qwen prompt appends (#1928)

On the M2 Pro, the Step 0 Qwen3.5-9B Q4_K_M model can run a short
prompt append alongside independent decode rows in one Metal forward.
The projections share weights, while each prompt advances its own
convolution history and recurrent state. Only the decode rows produce
logits. A four-tile projection now packs each pair of activation tiles
together. Calibration and serving apply the same selection rule.

A 48-shape sweep tested 1, 2, 4, 8, 12 and 15 active streams and
1, 4, 8, 12, 16, 24, 28 and 31 prompt rows. Combining the work could
be slower when it needed a third tile or more than four tiles. Paged
dense Qwen uses the combined path at up to 16 decode rows and totals
of 2–16 or 25–32 rows. Contiguous KV, MTP and routed models keep
separate execution.

For the 29 eligible combinations, we alternated the combined and
separate paths inside one process with distinct slots and matching
inputs. Each started with 32 prefix tokens. We discarded the first
iteration and compared the fourth of six sorted step times. The
median reduction across shapes was 22.9% (range 4.97–44.54%). After
seven iterations, all 156 active-row greedy choices and all 29 prompt
continuations matched. The largest relative L2 difference in logits
was 0.072%. Arithmetic can vary with batch shape.

Two runs per build in opposite order used Go 1.27.5, eight slots,
4,096 shared tokens, no calibration, no prompt reuse and no speculation.
Four simultaneous requests generated 96 tokens each. After generation
started, the client submitted 20 sequential nine-token prompts with
one output token each. Median latency across 40 short requests fell
from 203.83 ms at `295f2ccf9` to 180.52 ms. Median elapsed time for
the entire workload fell from 6.15 to 5.67 seconds. All texts matched.

In one 64-client short trace per build with Transformers 5.27.1,
both used 16 automatic slots, a 2 GiB fit margin, 22,528 shared tokens,
9,216 per request and a 32-row mixed chunk. The revised server ran
first with fresh calibration. The baseline reused its calibration.
All 64 response hashes matched. Throughput was 165.99 versus 166.58
tokens/s and median per-stream ITL was 86.40 versus 86.14 ms. This
small difference does not establish a throughput gain at saturation.

### Mapped Qwen projections at the admission limit (#1928)

On the 19-core M2 Pro with Go 1.27.5, a Qwen3.5-9B Q4_K_M sweep
at `16e3d2c37` showed why adding one slot can hurt. With 32 paged
slots, 128 input tokens, eight warmups and 12 timed steps, throughput
fell from 183.36 tokens/s at 16 active rows to 132.87 at 17. The next
eight-row tile raised step time from 87.26 to 127.95 ms. At 32 rows
throughput reached 204.09 tokens/s but a step took 156.80 ms.

We tested one, two, four and eight SIMD groups per Metal threadgroup.
For mapped Q4_K and Q6_K chunks of 9–24 rows the M2 Pro now uses one
group, covering eight outputs. Grouped QKV keeps its existing layout.
An experiment extending this change to smaller Q4_K batches lost 2.2%
on eight-stream Qwen3.5-9B decode, so those keep two groups.

Across three alternating process pairs with rotating weight buffers,
a 4,096-output, 12,288-input Q4_K projection fell from 443.58 to
410.38 µs at 16 rows and from 745.76 to 649.30 µs at 24. Gains varied
by shape. The 1,024-output, 4,096-input Q4_K projection at 24 rows
rose from 88.86 to 91.98 µs. All 32 shape and batch combinations
produced identical output hashes.

We also compared 4,096 × 4,096 projections for each batch size
from 2 through 128. All 254 Q4_K and Q6_K hashes matched.

The Step 0 Q4_K_M models ran three pairs of processes per slot count,
reversing order in the middle pair. We allocated 16 slots for 4–16
streams and 24 slots for 17–24 streams with 512 KV tokens per slot.
Each stream had a 32-token prompt, eight warmups and 32 timed greedy
steps. The table shows median tokens/s and the median paired change.
Generated IDs and final float32 logits matched in all 36 comparisons.

| Model | Streams | 16e3d2c37 | Tuned | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 4 | 78.87 | 78.80 | -0.03% |
| Qwen3.5-9B | 8 | 149.86 | 149.43 | -0.28% |
| Qwen3.5-9B | 16 | 188.57 | 189.85 | +0.68% |
| Qwen3.5-9B | 17 | 136.47 | 141.15 | +3.40% |
| Qwen3.5-9B | 20 | 157.75 | 162.97 | +3.30% |
| Qwen3.5-9B | 24 | 183.89 | 189.60 | +3.21% |
| Qwen3-8B | 4 | 90.03 | 90.10 | +0.09% |
| Qwen3-8B | 8 | 178.17 | 178.14 | -0.02% |
| Qwen3-8B | 16 | 236.62 | 239.67 | +1.29% |
| Qwen3-8B | 17 | 162.55 | 169.94 | +4.54% |
| Qwen3-8B | 20 | 189.61 | 198.17 | +4.54% |
| Qwen3-8B | 24 | 227.89 | 238.16 | +4.51% |

One short HTTP replay per configuration used Transformers 5.27.1,
64 clients, 128 input and 256 output tokens per request, 22,528 shared
tokens, a 9,216-token request limit, a 2 GiB fit margin and a 256-row
microbatch. All three runs used 32 mixed prompt rows. All requests
completed and all response hashes matched across runs.

| Build and slots | Output tok/s | Median per-stream ITL |
| --- | ---: | ---: |
| 16e3d2c37 automatic, 16 | 166.63 | 86.27 ms |
| Tuned automatic, 16 | 167.68 | 85.63 ms |
| Tuned fixed, 64 | 181.18 | 296.06 ms |

Fresh calibration took 17.92 and 17.90 seconds for the automatic
runs. The fixed run reported provisional calibration with 64 slots
explicitly selected. The 0.6% automatic throughput difference needs
replication. Automatic reached 92.55% of the fixed result, below the
95% goal. The fixed plan exceeded the 100 ms balanced latency budget.

### Fitting short Qwen prompt tails beside active decodes (#1928)

At `35c912f60` the short replay usually reused 96 of 128 prompt
tokens. After reserving the last token for sampling, 31 prompt rows
could arrive alongside 15 decode rows. That forced two separate
forwards. Paged dense Qwen3.5 now leaves space for the 15 active rows
and schedules up to 17 prompt rows in that step. The scheduler counts
only decode rows ready to run. The existing shape check still chooses
whether to combine the work.

This applies when all remaining prompt spans fit individually within
the mixed chunk limit and that limit is at most 32. Standalone prefill,
larger chunks, MTP, routed models and contiguous caches retain their
previous budgets. On the mixed trace, keeping every chunk within 32
total rows reduced p99 inter-token latency to 183.69 ms but throughput
fell to 111.75 tokens/s. Halving prompt chunks after repeated stalls
reached 107.46 tokens/s. Both experiments slowed long prompts.

We used the Step 0 Qwen3.5-9B Q4_K_M model, Go 1.27.5 and Transformers
5.27.1 on the 19-core M2 Pro. Each replay used 64 clients, 32 arrivals/s,
seed 1867, 16 automatic slots, a 256-row microbatch, 22,528 shared KV
tokens, a 9,216-token request limit and a 2 GiB fit margin. Short jobs
used 128 input and 256 output tokens. The mixed replay replaced jobs
22 and 43 with 8,192 input and 32 output tokens each.

| Trace and build | Output tok/s | Median per-stream ITL | P99 ITL | Gaps over 200 ms |
| --- | ---: | ---: | ---: | ---: |
| Short, baseline | 168.16 | 85.41 ms | 214.15 ms | 741 |
| Short, short tails | 167.90 | 85.40 ms | 146.12 ms | 0 |
| Mixed, baseline | 114.85 | 86.01 ms | 275.40 ms | 4,449 |
| Mixed, short tails | 115.14 | 85.32 ms | 273.35 ms | 4,029 |

All requests completed. Each row is one replay. Both short runs used
cached calibration. Mixed used cached calibration for the baseline
and fresh calibration for the change. A second short baseline with
fresh calibration reached 167.40 tokens/s and 215.09 ms p99, also
with 741 gaps over 200 ms. Throughput differences are small. The
mixed trace still exceeds the 200 ms stall target.

Six short and five mixed response hashes changed. To check the effect
of splitting a 31-row append after a 96-token prefix, we compared
separate execution with three splits at each of 9, 12 and 15 active
streams. Both paths consumed the same tokens over ten steps including
eight subsequent steps with the new stream. All 1,152 greedy choices
matched. The largest relative L2 difference in a logits row was 0.18%.
These checks do not establish identical free-running generations.

### Parallel attention for short appends to long paged prefixes (#1928)

At `0daa5c56c` a 32-row prompt append on Qwen3.5-9B ran only 16
Metal threadgroups for each full attention layer. Each group scanned
the whole prefix. On M2 Pro, paged appends of 32–63 rows with head
dimension 128 or 256 now split the keys once the prefix reaches 1,024
tokens. The grid targets 384 groups with at most 24 partitions and at
least 64 prefix tokens per partition. The existing softmax merge and
44 MiB scratch limit apply. A failed scratch allocation falls back to
one partition.

Three process pairs alternated order on Go 1.27.5. Each sample timed
four attention calls, taking the median of seven samples after warmup.
The grid used 32, 47 and 63 queries, prefixes of 1,023, 1,024, 4,096
and 8,128 tokens, and four query heads per KV head. The 18 affected
shapes took 19.4–66.3% less time. All six 1,023-token controls stayed
within 0.4%. The maximum absolute difference against compact attention
across the grid was 0.000011. The reordered-slab tests also compare
against contiguous attention with unrelated rows before and after the
append.

| Head dimension | Query heads | Prefix | Queries | Before | Split |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 16 | 1,024 | 32 | 1.26 ms | 0.58 ms |
| 256 | 16 | 8,128 | 32 | 10.16 ms | 3.42 ms |
| 128 | 32 | 1,024 | 32 | 0.42 ms | 0.33 ms |
| 128 | 32 | 8,128 | 32 | 3.20 ms | 2.01 ms |

For each Step 0 Q4_K_M model, two processes appended the same synthetic
tokens to a 7,168-token paged prefix. We tested the baseline first for
Qwen3.5 and second for Qwen3. Each width advanced the same sequence
seven times, discarding the first timing and taking the median of six.
The next 12 fixed inputs per model gave matching greedy choices in all
24 comparisons. The largest relative L2 difference in logits was 0.061%.

| Model | Appended rows | Before | Split |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B | 32 | 185.66 ms | 143.01 ms |
| Qwen3.5-9B | 47 | 262.88 ms | 237.20 ms |
| Qwen3.5-9B | 63 | 292.82 ms | 266.25 ms |
| Qwen3-8B | 32 | 207.67 ms | 170.70 ms |
| Qwen3-8B | 47 | 403.08 ms | 308.82 ms |
| Qwen3-8B | 63 | 439.77 ms | 346.89 ms |

Two pairs of 64-client Qwen3.5-9B mixed replays used the same settings
and Transformers 5.27.1 workload as the short-tail experiment above.
Both builds selected 16 slots and a 32-row mixed chunk. The split build
ran first with fresh calibration. We reversed the order for the cached
pair. All 256 requests completed with the expected token counts.

| Calibration | Build | Output tok/s | Median per-stream ITL | P99 ITL |
| --- | --- | ---: | ---: | ---: |
| Fresh | Split | 119.76 | 85.38 ms | 232.94 ms |
| Fresh | Baseline | 115.16 | 85.39 ms | 272.40 ms |
| Cached | Baseline | 115.00 | 85.56 ms | 271.78 ms |
| Cached | Split | 120.01 | 85.77 ms | 229.89 ms |

Mean throughput rose 4.18% and the mean of the two p99 values fell
14.95%. The split runs still exceeded the 200 ms mixed-step target.
Response hashes matched in 127 of 128 pairwise comparisons. Request
38 differed in the cached pair. Splitting changes the reduction order,
and these measurements do not establish bitwise parity.

### Sharing Qwen activation loads across mapped projections (#1928)

On M2 Pro, mapped Q4_K and Q6_K projections with 25–32 input rows
and at least 4,096 outputs now reuse each unpacked weight across all
four eight-row tiles. With only 1,024 outputs this layout slowed
32-row projections by 11–18% in an exploratory sweep, so smaller
output matrices retain two slices. For 41–48 rows, one activation
pack feeds three 16-row slices. The host supplies the slice size to
the shader and distinguishes the two four-tile layouts in the pipeline
cache. Grouped QKV and narrow accumulation keep their existing layouts.

We compared against `f3ce4595b` using Go 1.27.5. Three process pairs
alternated order. Each sample rotated through distinct weight buffers
and used the median GPU time of nine passes after warmup. The table
shows medians across processes. The 32-row Q4_K case with 1,024
outputs is an unchanged control.

| Format | Outputs × inputs | Rows | Before | After |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 1,024 × 4,096 | 32 | 91.25 µs | 91.88 µs |
| Q4_K | 1,024 × 4,096 | 47 | 179.90 µs | 123.51 µs |
| Q4_K | 12,288 × 4,096 | 32 | 730.36 µs | 665.93 µs |
| Q4_K | 4,096 × 12,288 | 47 | 1,297.42 µs | 1,180.49 µs |
| Q6_K | 4,096 × 12,288 | 32 | 906.33 µs | 740.68 µs |
| Q6_K | 32,768 × 4,096 | 47 | 3,312.67 µs | 3,324.92 µs |

All 254 hashes matched for 4,096 × 4,096 projections at widths 2–128.
The regression test also checks 1,031 and 4,097 outputs in the same
process, including every tail of the sixth tile and a guard row.

We repeated the 7,168-token prefix experiment above. Each width used
one warmup and six timed appends in a single process per build. The
baseline ran first for Qwen3.5 and second for Qwen3. All 24 follow-up
logit vectors were bitwise identical.

| Q4_K_M model | Rows | Before | After |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B | 32 | 143.08 ms | 134.83 ms |
| Qwen3.5-9B | 47 | 238.37 ms | 228.55 ms |
| Qwen3.5-9B | 63 | 266.42 ms | 266.60 ms |
| Qwen3-8B | 32 | 170.55 ms | 161.84 ms |
| Qwen3-8B | 47 | 308.85 ms | 293.11 ms |
| Qwen3-8B | 63 | 347.66 ms | 346.76 ms |

A separate experiment enabled only the new six-tile layout and
combined 32 prompt rows with 9, 12 or 15 decode rows on Qwen3.5-9B.
At a 4,096-token prompt prefix this took 2.2–3.4% longer than separate
passes. The scheduler still uses separate passes at those widths.

Two Qwen3.5-9B mixed replay pairs used the same 64-client workload,
Transformers 5.27.1, 16 automatic slots and 32-row mixed chunk as the
paged attention experiment. We ran the baseline first with fresh
calibration and reversed the order with cached calibration. All 256
requests completed and all 128 paired response hashes matched.

| Calibration | Build | Output tok/s | Median per-stream ITL | P99 ITL |
| --- | --- | ---: | ---: | ---: |
| Fresh | Baseline | 120.12 | 85.33 ms | 229.71 ms |
| Fresh | Tuned | 122.89 | 85.44 ms | 220.58 ms |
| Cached | Tuned | 122.77 | 85.62 ms | 222.42 ms |
| Cached | Baseline | 119.99 | 85.56 ms | 230.45 ms |

Mean throughput rose 2.31% and the mean of the two p99 values fell
3.73%. Both tuned runs still exceeded the 200 ms mixed-step target.

### Mapped Qwen projections for larger prompt batches (#1928)

Compared with `566f642ca`, the M2 Pro now pairs activation loads for
every supported even number of eight-row tiles. With at least 4,096
outputs, 57–64 and 121–128 rows use 32-row slices. The 73–80 and
105–112 row ranges share one activation pack across 16-row slices.
For 89–96 rows, smaller output grids share a pack while larger grids
keep three balanced chunks. In the initial sweep, one pack for 96 rows
increased GPU time by 13.9% for a 4,096-output, 12,288-input Q6_K
projection. The existing three chunks were faster.

Three alternating process pairs used the same nine-pass rotating
weight benchmark as the preceding experiment. For 64 rows, the
12,288-output, 4,096-input Q4_K projection went from 1,467.75 to
1,322.85 µs. At 128 rows it went from 2,906.03 to 2,591.46 µs. The
32,768-output, 4,096-input Q6_K case improved 15.0% at 128 rows but
regressed 3.5% at 112 rows. All 254 output hashes matched for 4,096
× 4,096 projections at 2–128 rows. The regression tests check every
tail of the paired tiles and both sides of the output grid threshold.

For each Step 0 Q4_K_M model, the two Go 1.27.5 builds processed the
same synthetic inputs in a paged sequence. Starting at 1,024 tokens,
we appended each width seven times in the order shown, discarding the
first timing and taking the median of six. The baseline ran first on
Qwen3.5 and second on Qwen3. All 24 follow-up logit vectors matched
bit for bit. Times below are milliseconds.

| Rows | Qwen3.5-9B before | After | Qwen3-8B before | After |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 118.07 | 118.29 | 111.18 | 111.06 |
| 63 | 234.16 | 219.28 | 240.31 | 221.58 |
| 80 | 388.53 | 374.20 | 352.97 | 327.16 |
| 96 | 397.95 | 397.54 | 367.94 | 363.37 |
| 112 | 484.47 | 470.12 | 514.56 | 488.42 |
| 126 | 515.43 | 480.60 | 551.53 | 510.11 |
| 128 | 527.94 | 498.27 | 585.48 | 551.23 |

The Qwen3.5-9B short replay used Transformers 5.27.1, 64 clients,
32 arrivals/s, seed 1867, 128 input and 256 output tokens per job.
The 22,528-token pool, 9,216-token request limit, 2 GiB fit margin,
256-row microbatch and 32-row mixed chunk were the same throughout.
All 384 requests completed. Runs are listed in execution order.

| Build | Slots | Calibration | Output tok/s | Median per-stream ITL |
| --- | --- | --- | ---: | ---: |
| Baseline | Fixed 64 | Fresh | 191.81 | 295.97 ms |
| Baseline | Automatic 16 | Fresh | 169.35 | 85.41 ms |
| Tuned | Automatic 16 | Fresh | 169.41 | 85.44 ms |
| Tuned | Fixed 64 | Fresh | 204.86 | 274.53 ms |
| Tuned | Fixed 64 | Cached | 204.18 | 275.95 ms |
| Baseline | Fixed 64 | Cached | 191.63 | 296.39 ms |

All 192 same-configuration response pairs matched across builds.
Switching between 16 and 64 slots changed the same six responses
on both builds. At 64 slots, mean throughput improved 6.68% and the
mean of the median per-stream gaps fell 7.07%. Automatic throughput
was essentially unchanged. Relative to the fresh 64-slot result,
automatic throughput fell from 88.29% to 82.69%, below the 95% goal.
Only the automatic plan met the 100 ms balanced latency target.

### Reading the Qwen attention gate from its projection (#1928)

At `9982ca896` each full attention layer copied the second half of
every projected head into gate scratch. The sigmoid covered the
largest previous prefill even when the current batch held fewer rows.
The shared Metal gate now uses a scalar per head for Liquid models
and the trailing logits of each packed head for Qwen3.5. Other
recorders reuse the consumed query buffer. The allocation estimate
and decoder both drop a float32 gate vector per row.

On the 19-core M2 Pro, 16 simultaneous 128-token prompts on Qwen3.5-9B
Q4_K_M grew the previous gate scratch to 2,048 × 4,096 floats (32 MiB).
We disabled asynchronous recording for profiling and took the median
of four decode steps after one warmup. The eight sigmoid calls alone
took 2.78 ms per step. Eight packed gates including multiplication took
0.064 ms. Copies fell from 16 to eight. Profiled command duration fell
from 90.46 to 88.36 ms. A separate initial allocation check at 1,024
context tokens measured 5,190,615,040 bytes against 5,190,668,928
projected bytes.

Uninstrumented Go 1.27.5 runs used 16 paged slots, 512 tokens per slot,
eight warmup steps and 32 timed greedy steps. Three process pairs per
prompt length reversed order in the middle pair. All 18 paired hashes
of token IDs and final float32 logits matched. Throughput is the median
across runs and change is the median paired difference.

| Prompt tokens per stream | Streams | Before tok/s | Packed tok/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 79.42 | 79.18 | −0.29% |
| 32 | 8 | 150.11 | 152.05 | +0.94% |
| 32 | 16 | 189.70 | 191.70 | +1.20% |
| 128 | 1 | 31.44 | 31.49 | +0.16% |
| 128 | 8 | 146.33 | 150.37 | +2.73% |
| 128 | 16 | 184.20 | 190.70 | +3.57% |

Two opposite-order automatic short replay pairs used Transformers
5.27.1 and the same 64-client settings as the larger prompt batch
experiment. All four runs selected 16 slots and a 32-row mixed chunk.
All 256 requests completed and all 128 paired response hashes matched.

| Build in run order | Calibration | Output tok/s | Median per-stream ITL | P99 ITL |
| --- | --- | ---: | ---: | ---: |
| Packed | Provisional | 170.63 | 85.00 ms | 133.56 ms |
| Baseline | Fresh | 169.36 | 85.43 ms | 135.94 ms |
| Baseline | Cached | 169.33 | 85.32 ms | 136.35 ms |
| Packed | Fresh | 170.84 | 84.93 ms | 133.47 ms |

Mean automatic throughput rose 0.82% and the mean of the two p99
values fell 1.93%. These paired runs do not establish the 95% target
relative to a new fixed-slot sweep.

### Q5_K matrix projections in Qwen3.5 (#1928)

The Step 0 Qwen3.5-9B Q4_K_M checkpoint includes 24 Q5_K state
projections and 24 Q5_K query/key/value projections. At `8958fcdd9`
the 48 dispatches took a median 11.64 ms per profiled 16-stream step
after 128 prompt tokens per stream. We tried one SIMD group per
threadgroup, loading two activation tiles together and unpacking
adjacent quantized values as a byte pair, separately and in combination.

On the M2 Pro, half-input Q5_K projections now use one SIMD group
when both matrix dimensions reach 4,096 or the batch needs four or
six eight-row tiles. Even tile counts on that path share a half4 load.
The shader and packer use the same specialization. An exploratory
version with only an output threshold slowed four- and eight-stream
2B decode by 0.22% across five paired 128-step runs. The final rule
keeps those small decode shapes on the original path.

Go 1.27.5 ran three alternating process pairs using rotating weight
buffers and nine timed passes after warmup. At 16 rows, median GPU
time fell from 164.95 to 155.52 µs for 4,096 × 4,096 and from 292.20
to 284.88 µs for 8,192 × 4,096. At 48 rows these fell from 571.34
to 393.29 µs and from 1,026.59 to 735.42 µs respectively. All 63
hashes for 2–64 rows of the square 4,096 projection matched. Tests
also compare partial tiles with independent eight-row projections,
check guard rows and exercise both pipeline layouts in one process.

On each Q4_K_M model, three process pairs started with 1,024 cached
tokens and appended each width seven times in the order shown. Times
are medians in milliseconds after one warmup at each width. Changes
are median paired differences. All 72 follow-up logit vectors matched
bit for bit.

| Model | Appended tokens | Before | After | Time change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 16 | 21.80 | 22.00 | +0.03% |
| Qwen3.5-2B | 24 | 31.64 | 31.67 | +0.25% |
| Qwen3.5-2B | 32 | 33.04 | 32.46 | -2.10% |
| Qwen3.5-2B | 48 | 48.36 | 47.02 | -2.76% |
| Qwen3.5-2B | 64 | 57.15 | 57.36 | +0.86% |
| Qwen3.5-9B | 16 | 73.04 | 72.37 | -0.78% |
| Qwen3.5-9B | 24 | 107.32 | 106.65 | -0.63% |
| Qwen3.5-9B | 32 | 116.80 | 113.80 | -2.56% |
| Qwen3.5-9B | 48 | 195.64 | 184.11 | -5.91% |
| Qwen3.5-9B | 64 | 214.61 | 211.87 | -1.33% |

For decode, three alternating pairs started each stream with 32
prompt tokens, warmed up for eight steps and timed 32 greedy steps.
The 9B median paired changes at 4, 8 and 16 streams were +0.02%,
−0.20% and +0.58%. The corresponding 2B changes were −0.36%, −0.25%
and −1.52%. All 18 paired hashes covering token IDs and final logits
matched. The 2B matrices have only 2,048 inputs, so at these decode
widths both builds use the original two-group layout. Five additional
2B pairs with 128 timed steps gave +0.24%, +0.27% and +0.07%,
respectively. All 15 hashes matched. The short-run slowdown did
not repeat.

A Qwen3.5-9B mixed replay used Transformers 5.27.1, 64 clients, 16
automatic slots, a 32-row mixed chunk and the same 22,528-token
pool as above. The first pair used fresh calibration and the reverse
pair used cached calibration. Both trials used the initial selection
rule. Narrowing the rule for small inputs leaves both 9B Q5_K shapes
on the same path. We also replayed the final build with fresh
calibration.

| Build in run order | Output tok/s | Median per-stream ITL | P99 ITL |
| --- | ---: | ---: | ---: |
| Baseline | 124.54 | 84.86 ms | 217.74 ms |
| Initial | 126.16 | 84.27 ms | 215.14 ms |
| Initial | 126.12 | 84.54 ms | 213.65 ms |
| Baseline | 124.42 | 85.09 ms | 218.64 ms |
| Final | 126.22 | 84.26 ms | 213.73 ms |

All 320 requests completed. Request 38 differed from baseline in
both initial runs. Both hashes also occurred in the earlier paged
attention experiments. The final replay matched all 64 baseline
responses. This does not establish deterministic concurrent output.
The p99 gap remains above the 200 ms mixed-step target.

### Partial query tiles over long paged prefixes (#1928)

At `199829652`, a 31-row append used compact attention while a
32-row append could partition its keys across GPU threadgroups.
On M2 Pro, spans of 16–31 consecutive rows now use the same masked
32-row tile when the prefix has at least 1,024 tokens and heads are
128 or 256 wide. The backend checks each span independently, including
the attention window. Shorter spans and prefixes retain the compact
path. An experimental 16-row tile required a second tile at 17 rows
and lost to the masked 32-row tile on both head dimensions.

The Go 1.27.5 grid covered 90 combinations of head dimension, prefix
length and query count, using four query heads per KV head. For each
build we took the median of seven samples of four calls per process,
then the median across three alternating process pairs. All 48 changed
shapes were faster, with reductions of 17.23–74.56%. The largest
absolute difference against compact attention was 0.00000108 across
those shapes. Reordered slab tests cover both sides of the thresholds,
including compact rows before and after the tiled span.

| Head dimension | Prefix tokens | Queries | Before | After |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 1,024 | 16 | 0.63 ms | 0.52 ms |
| 256 | 8,128 | 31 | 7.23 ms | 3.22 ms |
| 128 | 1,024 | 16 | 0.57 ms | 0.33 ms |
| 128 | 8,128 | 31 | 8.25 ms | 2.10 ms |

The Step 0 Q4_K_M models started with 7,168 cached tokens. Each
process appended each width seven times in the order shown, discarding
the first sample and taking the median of six. The baseline ran first
for Qwen3.5 and second for Qwen3. All 24 greedy choices on subsequent
fixed inputs matched. The largest relative L2 difference in logits
was 0.078%. Times are milliseconds.

| Appended tokens | Qwen3.5-9B before | After | Qwen3-8B before | After |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 93.45 | 87.47 | 196.63 | 122.50 |
| 17 | 125.87 | 118.68 | 233.84 | 153.39 |
| 24 | 137.04 | 120.16 | 295.28 | 156.10 |
| 31 | 155.37 | 129.24 | 368.47 | 168.18 |
| 32 | 129.22 | 129.83 | 170.16 | 169.98 |

One mixed replay per configuration used Transformers 5.27.1, the
Qwen3.5-9B checkpoint, fresh calibration, 64 clients, 16 automatic
slots, a 32-row mixed chunk and the same 22,528-token pool as above.
The scheduler experiments used the new attention path. The combined
limit reserves space for active decode rows within 32 total rows.
The 24-row experiment limited long prompt chunks when more than
eight rows were decoding.

| Configuration | Output tok/s | Median per-stream ITL | P99 ITL | Gaps over 200 ms | Texts differing from baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 125.73 | 84.84 ms | 213.87 ms | 2,437 | 0 |
| Attention only | 126.24 | 84.36 ms | 213.50 ms | 2,391 | 0 |
| Combined limit throughout | 122.48 | 84.43 ms | 153.92 ms | 0 | 3 |
| Combined limit after 1,024 tokens | 121.58 | 84.50 ms | 195.95 ms | 55 | 3 |
| Combined limit after 2,048 tokens | 121.61 | 84.42 ms | 196.94 ms | 60 | 7 |
| 24 prompt rows | 114.78 | 84.40 ms | 204.21 ms | 937 | 4 |

All 384 requests completed. We kept the existing scheduler because
every scheduling experiment reduced throughput. Most long-prompt
chunks in this replay still use the unchanged 32-row path. The small
end-to-end difference for attention alone needs replication, and p99
remains above the 200 ms target.

### Starting fresh DeltaNet prompt slots on Metal (#1928)

At `8f2715098`, each recurrent layer copied a zero matrix to the
destination slot before processing a fresh prompt span. A batch of
16 new Qwen3.5-9B sequences issued 384 such copies with a combined
payload of 768 MiB. The Metal kernel now initializes its private state
to zero when the span starts at position zero. Appends still read
the previous matrix. Independent decode rows use their own positions.

Only convolution history needs a zero buffer. On the 9B checkpoint
that buffer shrank from 2 MiB to 96 KiB. A slot-reuse regression test
compares logits for a fresh prompt beside a continuing sequence,
with and without an earlier occupant of the fresh slot. Disabling the
reset caused this test to fail.

On M2 Pro with Go 1.27.5, three alternating process pairs per Q4_K_M
checkpoint used 16 paged slots and 8,192 pool tokens. Each iteration
allocated fresh sequences, timed cache-only prefill, read logits for
one more token and released the sequences. Each process discarded two
warmups and took the median of five timings. All 30 paired hashes of
the seven sets of follow-up logits matched. Times are medians across
processes in milliseconds. Changes are median paired differences.

| Model | Slots used | Tokens per prompt | Before | After | Time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 1 | 32 | 108.78 | 108.12 | -0.67% |
| Qwen3.5-9B | 4 | 8 | 111.68 | 109.15 | -2.29% |
| Qwen3.5-9B | 16 | 2 | 129.87 | 121.22 | -6.67% |
| Qwen3.5-9B | 16 | 8 | 470.05 | 462.10 | -1.74% |
| Qwen3.5-9B | 16 | 16 | 973.91 | 967.68 | -0.67% |
| Qwen3.5-2B | 1 | 32 | 30.30 | 30.19 | -0.39% |
| Qwen3.5-2B | 4 | 8 | 31.64 | 30.89 | -2.38% |
| Qwen3.5-2B | 16 | 2 | 44.51 | 38.68 | -13.08% |
| Qwen3.5-2B | 16 | 8 | 125.64 | 120.43 | -4.07% |
| Qwen3.5-2B | 16 | 16 | 200.91 | 196.42 | -2.28% |

Steady decode controls used 32 prompt tokens per stream, eight
warmups and 32 timed greedy steps. At 4, 8 and 16 streams the median
paired changes over three pairs ranged from −0.28% to +0.32% across
both models. All 18 paired token and logit hashes matched.

On the 9B model we also ran two opposite-order bursts of 64 simultaneous
requests per build with Transformers 5.27.1, 16 fixed slots, calibration
off and prompt caching disabled. Each request contained 22 or 23 input
tokens and produced four output tokens. Mean completion time for the
whole burst fell from 6.464 to 6.413 seconds. All 128 paired responses
matched. An initial two-token trial had no inter-event timing samples
and was excluded.

The standard 64-client short replay with automatic admission and prompt
reuse showed little effect. The baseline with cached calibration reached
172.32 tokens/s and the revised build with fresh calibration reached
172.36 tokens/s. Both chose 16 slots and returned identical text on all
64 requests. This replay does not establish a steady throughput gain.

### Q4_K high-nibble scaling on M2 Pro (#1928)

At `563692499`, unpacking the high four bits of each byte shifted
four words per band in the mapped projection kernel. The shader now
masks those bits in place and multiplies the float32 band scale by
1/16 once. The minimum, half conversion and accumulation order stay
the same. Tests select both bytes in each band and exercise small
and large scales. All 254 Q4_K and Q6_K projection hashes matched
on 4,096 × 4,096 matrices at widths 2–128.

The Go 1.27.5 comparison used three process pairs, reversing order
in the middle pair. Rotating weight buffers through nine timed passes
gave the following median GPU times for 16 input rows.

| Q4_K outputs × inputs | Before | After |
| --- | ---: | ---: |
| 4,096 × 4,096 | 147.48 µs | 143.89 µs |
| 12,288 × 4,096 | 383.95 µs | 377.49 µs |
| 4,096 × 12,288 | 411.15 µs | 404.15 µs |

An instrumented 16-stream Qwen3.5-9B run after 128 prompt tokens per
stream showed little difference in total GPU time. Median command
duration over four steps after one warmup was 87.66 versus 87.96 ms.
The uninstrumented decode comparison below used 32 prompt tokens per
stream, 16 paged slots, 512 tokens per slot, eight warmups and 32
timed greedy steps. All 27 paired token and logit hashes matched.
Rates are median aggregate tokens/s. Changes are median paired gains.

| Q4_K_M model | Streams | Before | After | Change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 4 | 79.47 | 81.26 | +2.26% |
| Qwen3.5-9B | 8 | 151.71 | 154.83 | +2.06% |
| Qwen3.5-9B | 16 | 192.63 | 194.46 | +1.11% |
| Qwen3-8B | 4 | 90.12 | 92.57 | +2.72% |
| Qwen3-8B | 8 | 177.70 | 183.03 | +3.09% |
| Qwen3-8B | 16 | 239.26 | 242.90 | +1.52% |
| Qwen3.5-2B | 4 | 268.33 | 273.45 | +1.84% |
| Qwen3.5-2B | 8 | 499.57 | 509.30 | +1.72% |
| Qwen3.5-2B | 16 | 629.24 | 631.32 | +0.64% |

For Qwen3.5-2B and 9B, three alternating process pairs also measured
16, 24, 32, 48 and 64-token appends starting with 1,024 cached tokens.
Each width had one warmup and six timed appends. The median paired
time changes ranged from −1.01% to +0.58%. All 72 follow-up logit
vectors matched bit for bit.

One short replay per build and slot setting used Qwen3.5-9B,
Transformers 5.27.1, 64 clients, 32 arrivals/s, seed 1867, 128 input
and 256 output tokens per request. All runs used fresh calibration,
22,528 shared tokens, a 9,216-token request limit, a 256-row microbatch
and a 2 GiB fit margin. All 256 requests completed.

| Build in run order | Slots | Output tok/s | Median per-stream ITL |
| --- | --- | ---: | ---: |
| Baseline | Automatic 16 | 172.33 | 84.30 ms |
| Tuned | Automatic 16 | 173.74 | 83.59 ms |
| Tuned | Fixed 64 | 209.43 | 269.86 ms |
| Baseline | Fixed 64 | 208.83 | 270.64 ms |

All 128 same-configuration response pairs matched across builds.
Switching between 16 and 64 slots changed the same six responses
in both builds. Automatic throughput rose from 82.52% to 82.96% of
the corresponding fixed result in this sample, below the 95% target.
Only automatic mode met the 100 ms median latency goal.

### Keeping reusable prefixes under KV pressure (#1928)

At `3138dc9d4`, trimming a slot put its earliest page at the front
of the idle queue among pages released together. Prefix lookup stops
at the first missing page, so recycling that page could make the rest
of the chain unreachable. Metal now queues the tail first within each
release. Older idle pages still take priority, and pages with another
live reference stay out of the eviction queue.

We compared three alternating process pairs per Q4_K_M model on the
M2 Pro with Go 1.27.5. Each decoder had one slot. We saved a 512-token
prefix, appended one or three full 32-token pages and published the
consumed history. The pool held exactly that sequence. An unrelated
uncached request then used as many pages as the suffix. We measured
reattaching the original prompt, recomputing any missing prefix and
downloading the next token's logits. The control omitted the unrelated
request. All 18 paired logit hashes matched.

| Model | Pages recycled | Tokens reused before / after | Median before | Median after |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 0 | 512 / 512 | 34.12 ms | 34.21 ms |
| Qwen3.5-9B | 1 | 0 / 512 | 1,535.98 ms | 33.59 ms |
| Qwen3.5-9B | 3 | 0 / 512 | 1,536.40 ms | 33.75 ms |
| Qwen3-8B | 0 | 512 / 512 | 31.41 ms | 31.55 ms |
| Qwen3-8B | 1 | 0 / 512 | 1,461.26 ms | 31.35 ms |
| Qwen3-8B | 3 | 0 / 512 | 1,461.44 ms | 31.45 ms |

Three alternating HTTP pairs used Qwen3.5-9B, Transformers 5.27.1,
one fixed slot, a 576-token paged pool, 256-row microbatches and no
calibration or speculation. A 513-token chat generated 33 tokens.
An uncached 64-token chat generated one token, then the original chat
requested four tokens. Median time to first token on that last request
fell from 1,962.04 to 35.78 ms with 512 tokens reused instead of zero.
All nine paired responses matched. This measures a repeated prompt
after eviction and does not predict sustained decode throughput.

### Admitting prompts that can share pending KV pages (#1928)

At `e55e1529d` the scheduler charged an incoming request for pages
that a running prompt was about to share. With a tight pool this
could serialize the requests before the scheduler could recognize
their common prefix. Metal now considers the longest eligible live
fork when committed pages alone cannot make the request fit. It
counts only whole pages, reserves the sampling token, respects
adapter identity and keeps potentially attached pages in the budget.
Recurrent state must still be at or before the shared boundary.

On the M2 Pro with Go 1.27.5, two 488-token prompts requested 16
greedy tokens each in a 544-token pool. Both were queued before the
first prefill. The matching pair shared 480 tokens. The control
changed the first token of the second prompt. Times are medians of
three alternating process pairs from admission to both completions.
All 12 paired token hashes matched.

| Q4_K_M model | Shared tokens | Before | After | Prefill tokens before / after |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 480 | 4.693 s | 2.642 s | 974 / 494 |
| Qwen3-8B | 480 | 2.526 s | 2.442 s | 494 / 494 |
| Qwen3.5-9B | 0 | 4.706 s | 4.709 s | 974 / 974 |
| Qwen3-8B | 0 | 4.485 s | 4.488 s | 974 / 974 |

The dense decoder could already reuse pages after publication.
Qwen3.5 also needs a recurrent snapshot at the fork position.

The Qwen3.5-9B HTTP test used Transformers 5.27.1, two 500-token
chats arriving 50 ms apart, eight output tokens each, 256-row
microbatches, a 544-token shared pool and speculation off. The
tokenizer found 489 common tokens. The second request reused 480
instead of zero. With two fixed slots and calibration off, the median
of three pairs fell from 4.192 to 2.391 seconds.

Automatic admission selected four slots on both builds. We reversed
the order between fresh and cached calibration. Mean time for both
chats fell from 4.195 to 2.400 seconds. Mean first-token latency rose
from 1.881 to 2.046 seconds for the first chat and fell from 3.916
to 1.996 seconds for the second. All ten paired HTTP responses matched
across the fixed and automatic tests. These results apply to overlapping
prompts under KV pressure. They do not measure steady decode throughput.

### Accounting for multiple pending prefix forks (#1928)

At `2baf3aa41`, admission could discount a candidate's shared prompt
but still charged already admitted followers for pages they would
receive from another slot. With three or more requests this could
block a second branch until the first branch finished. Under pool
pressure the scheduler now counts only unallocated shared pages,
using an earlier eligible leader for each pending follower. Each
request keeps its own sampling page. The common path that fits
without sharing still returns before comparing prompt histories.

On M2 Pro with Go 1.27.5, four 488-token prompts requested 16 greedy
tokens each in an 832-token pool. All prompts shared the first 256
tokens. Each pair shared 480 tokens. The control changed the first
token of each prompt. Three alternating process pairs per model gave
these median completion times. All 12 paired token hashes matched.

| Q4_K_M model | Input | Before | After | Prefill tokens before / after |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | Shared | 5.258 s | 3.566 s | 988 / 732 |
| Qwen3-8B | Shared | 3.934 s | 3.425 s | 732 / 732 |
| Qwen3.5-9B | Unrelated | 9.372 s | 9.376 s | 1,948 / 1,948 |
| Qwen3-8B | Unrelated | 8.929 s | 8.917 s | 1,948 / 1,948 |

Two opposite-order HTTP pairs used Qwen3.5-9B, Transformers 5.27.1,
four 500-token chats arriving 50 ms apart, eight output tokens per
chat, a 256-row microbatch, the same pool size and speculation off.
The tokenizer found 269 tokens common to all four and 489 common
within each pair. The scheduler reused 1,216 tokens, up from 960.
Fresh and cached calibration both chose four slots.

Mean elapsed time fell from 4.726 to 3.471 seconds. Mean time to first
token rose by 1.09 seconds for the first two requests and fell by 1.26
seconds for the last two. All eight paired responses matched. This
measures overlapping prompts with a constrained pool.

### Avoiding incomplete calibration samples (#1928)

At `13ed41563`, a probe could spend most of its budget collecting a
median that it would have to discard. After three warmups the probe now
checks whether nine more steps at the fastest warmup rate fit before
the reserved closing anchor. A skipped probe contributes no timing.
The per-step deadline check still applies if the device slows down.

On M2 Pro with Go 1.27.5 and Qwen3.5-9B Q4_K_M, two opposite-order
pairs of direct calibration runs used 16 slots and a 104,480-token
pool. Both builds measured seven decode points and estimated the
eighth. With a 10-second budget, mean calibration time fell from
8.96 to 8.00 seconds. One baseline run flagged anchor drift. With
the default 20-second budget, both builds averaged 18.1 seconds and
measured 256 standalone prompt rows and 32 mixed rows.

Two opposite-order pairs of `gollama --calibrate only --calibrate-budget 15s`
used separate empty caches and four seconds of idle time before each
launch. The reported times were 13.554 and 13.551 seconds before,
10.168 and 10.225 seconds after (24.8% less on average). All four
measured the same six decode points and chose 16 slots, 512 standalone
rows, 32 mixed rows and automatic speculation. This measures fresh
calibration time only. A preliminary sequence without idle time hit
the busy-GPU guard and was excluded in full.

### Measuring the first stream above 16 (#1928)

At `77c9987ea`, the temporary KV pool could stop at 16,416 tokens
even with room for all 64 short probes in the serving plan. A 512-token
midpoint needs 544 tokens per slot once the timed steps cross the page
boundary. The temporary decoder now allows up to 34,816 tokens for
the short grid, bounded by the serving pool. Pages grow on demand.

Widening the grid alone exposed an interpolation error. On M2 Pro,
Qwen3.5-9B Q4_K_M measured 79.4 ms at 16 streams and 139.3 ms at 32.
The throughput profile chose 25 slots. In two opposite-order HTTP
pairs this reduced throughput from 198.6 to 162.9 output tokens/s.
Measuring 17 streams directly exposed the jump to 115.9 ms from
79.0 ms at 16. The planner kept 16 slots. The 32-stream probe runs
before 17 so a steep local slope cannot consume the budget for wider
probes through extrapolation.

With Go 1.27.5, the final comparison used two opposite-order pairs
of cached server launches, each with 48 simultaneous one-token
prompts, 64 greedy outputs per request, EOS ignored and prompt reuse
disabled. All 96 paired response hashes matched. Mean throughput
was 199.2 tokens/s before and 201.1 after, within 1% on this workload.
The fresh runs behind these caches took 17.31 and 13.41 seconds.
The revised run measured nine decode points, up from six. The
20-second budget left no complete prompt median on the revised run.
Both plans used 512 standalone and 32 mixed rows.

On Qwen3.5-2B Q4_K_M the old pool already accommodated the wide
grid. The extra point measured 38.0 ms at 17 streams. With the same
throughput profile and HTTP workload the plan changed from 29 to 16
slots. The first 16 completions arrived in 1.86 seconds on average,
down from 2.80. Request 24 in completion order moved from 2.80 to
3.67 seconds as more requests waited in the queue. Aggregate throughput
fell 1.4%, from 568.5 to 560.6 tokens/s. All 96 paired response hashes
matched. Only fresh, cacheable calibrations were replayed. Two earlier
2B candidate calibrations were provisional.

### Indexed 512-wide Q5_K experts on M2 Pro (#1928)

On `cb43c351f`, the Qwen3.6-35B-A3B UD-Q4_K_M checkpoint used Q5_K
down projections in 37 of 40 routed layers. Each 512-element input
spans two blocks. Eight lanes process a block, so half of each
32-lane SIMD group had no weight data. On M2 Pro, the second half
now computes another pair of output channels. Each half reduces its
own partial sums in the original order. Other devices and widths
keep the existing implementation.

Using Go 1.27.5, eight profiled single-token steps after ten warmups
attributed 3.09 ms per step to all 40 routed down projections before
the change and 1.78 ms with the packed kernel. These times include
the three unchanged Q6_K layers. Three fresh pairs of processes
alternated the build order. The second generation in each process
gave median decode rates of 33.88 and 35.51 tokens/s (+4.8%).
Each used a five-token prompt and 64 decode steps after the first
prediction. All 65 greedy token IDs matched. A preliminary repeat
overlapped another inference workload and is excluded.

On the same checkpoint and prompt (“The capital of France is”),
[llama.cpp b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361)
(`96ffc6887`, macOS ARM64) reported a median 43.45 tokens/s for
those 64 steps across six localhost requests. The text matched.
This compares GoAI decoder wall time with llama-server's internal
evaluation timer. Both exclude prompt processing and HTTP overhead.

For a separate numerical check, both builds ran 12 fixed-input steps
at each of one, two and four active streams. The SHA-256 digests of
all float32 logits matched at each width. We also compared a two-expert
fixture against CPU inference. The Q8_0 experiments did not produce
a consistent additional gain and were dropped.

Two server launches per arm each handled three non-streaming requests
for 65 greedy output tokens with prompt caching disabled. The order was
llama-server, baseline, candidate and then the reverse. All 18 responses
matched. Median wall times including prefill were 1.982 s on the baseline,
1.892 s on the candidate and 1.556 s on llama-server. Each process used
one slot and a 512-token context. GoAI used `--calibrate off`,
`--speculative off` and `--fit-target 1024`. An earlier baseline startup
failed its RAM check. The comparison ran once free memory recovered.

### Shared expert gating on M2 Pro (#1928)

Qwen3.6-35B-A3B UD-Q4_K_M applies a sigmoid gate to a shared
expert at each of its 40 layers. At `b06dc4b8a`, each gate used
a single-column MPS matrix multiply followed by a sigmoid and a
weighted residual add. Those 40 MPS calls were absent from the
per-kernel timestamp table. A single recorded Metal operation now
handles the three steps for width 2,048 and batches of 1–31 rows
on M2 Pro. The fallback covers other devices and shapes.

A parallel reduction changed logits near expert routing boundaries.
The retained kernel stages the input and weights in parallel, then
accumulates the dot product in input order. All float32 logits
matched the baseline for 16 fixed-input steps at each of 1, 2, 4
and 8 active streams (240 prediction rows total).

On Go 1.27.5, three alternating process pairs used one slot, a 256-token
paged pool and the prompt “The capital of France is”. We timed 64
decode steps after the first prediction on the second generation in
each process. All 65 token IDs matched. Median decode rate rose from
35.45 to 50.93 tokens/s (+43.7%).

Two additional process pairs reserved 31 slots and ran 16 fixed-input
steps at each width in increasing order. The table averages the rates
from the median of the last 11 steps per process. All selected token
IDs matched at each width.

| Active streams | Baseline tokens/s | Fused tokens/s |
| ---: | ---: | ---: |
| 1 | 36.3 | 50.5 |
| 2 | 47.8 | 74.4 |
| 4 | 60.6 | 107.6 |
| 8 | 72.5 | 146.1 |
| 16 | 96.7 | 151.0 |
| 31 | 132.0 | 180.4 |

For the localhost comparison we used the same files, one slot,
512 context tokens, greedy sampling and no prompt cache. GoAI used
`--calibrate off --fit-target 1024 --speculative off`. Each arm
served three requests in each of two processes, reversing the
order on the second pass. Median time including prefill and 65
output tokens fell from 1.898 to 1.322 seconds. The macOS ARM64
build of [llama.cpp b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361)
(`96ffc6887`) took 1.562 seconds. All 18 responses matched.

For eight simultaneous requests we used eight slots and a 4,096-token
context budget. Each request asked for the capital of a different
country with five prompt tokens and 64 greedy outputs, ignoring EOS.
There were three bursts per process, again with two launches per arm
and reversed order. All 144 requests completed.

| Server | Median burst duration | Median output tokens/s |
| --- | ---: | ---: |
| GoAI baseline | 7.481 s | 68.44 |
| GoAI fused | 3.839 s | 133.36 |
| llama-server b13361 | 5.601 s | 91.43 |

Of 48 paired GoAI replies, 46 matched byte for byte. Both differences
were on the China prompt. Both GoAI builds produced the same two
variants across repetitions. llama-server matched 37 of the 48
baseline replies. The burst comparison measures throughput under
variable batching. The fixed-input checks above isolate numerical parity.

### Measuring mixed prompt work under a short calibration budget (#1928)

At `224f4eb44`, a 256-row standalone prompt that could not finish
its median also prevented measurement of smaller mixed steps. The
new probe uses the most recent standalone sample to budget a mixed
step with one active decoder. Only a complete median enters the
cache. A mixed-only result cannot select a standalone chunk or serve
as the baseline for expanded-weight caching. The startup report
explains the chosen mixed limit. An automatic pool that grows after
a cached launch now updates the saved preference. A smaller live
budget still takes priority.

On M2 Pro with Go 1.27.5, Qwen3.5-9B Q4_K_M measured a 32-row mixed
step at 141.5 ms on the default profile. Calibration took 15.52 s.
Three cached starts gave identical reports with 16 slots and 265,056
shared KV tokens. With `--min-stream-tps 16`, the 125 ms stall budget
reduced the mixed limit from 32 to 28 rows. Cold calibration with that
floor took 13.72 s before and 15.40 s after. Both plans had ten slots.

For each replay we submitted a 481-token request after the fourth
token of a 48-token stream. The incoming request generated four tokens.
Both used greedy sampling with EOS ignored and prompt caching disabled.
Two launches per arm each ran three pairs, reversing the launch order
on the second pass. GoAI used its cached automatic plan with the 16
tokens/s floor. The macOS ARM64 build of
[llama.cpp b13362](https://github.com/ggml-org/llama.cpp/releases/tag/b13362)
(`3f4c934b9`) used ten slots and 40,960 context tokens.

| Server | Longest token gap during overlap | Incoming request | Existing stream, first to last token |
| --- | ---: | ---: | ---: |
| GoAI baseline | 146 ms | 2.419 s | 3.261 s |
| GoAI revised | 119 ms | 2.277 s | 3.055 s |
| llama-server b13362 | 1,570 ms | 1.912 s | 3.313 s |

Each column reports the median of six runs. One revised run had a
150 ms gap, so the budget is a scheduling target. All paired responses
matched. The incoming request completed fastest on llama-server.

In a separate recovery test we reduced the saved pool preference to
4 GiB in an isolated cache. Before stabilizing the recovered capacity,
the next three launches selected 275,776, 275,392 and 274,496 tokens
as available RAM fell by 40 MiB. On a tight fit, recovery now leaves
64 MiB of headroom where possible and rounds the surplus above one
full trained context down to whole 256 MiB growth extents. Repeating
the test produced three identical cached reports with 270,336 tokens.
A lower live limit still reduces the pool. Explicit fits bypass this
preference.

The 35B Qwen3.6 run could not start under the default margin during
this session. The initial fit was 2.74 GiB short before KV allocation.

### Sharing prompt projections with one to four active decodes (#1928)

At `7b50a770e`, a long prompt with a 32-row limit used a standalone
forward pass followed by a separate decode. Paged dense Qwen3.5 now
reserves room for up to four ready decode rows within that 32-row
projection. The prompt-only limit, wider mixed limits, routed models,
MTP and contiguous KV keep their previous behavior.

On M2 Pro with Go 1.27.5, the Qwen3.5-9B Q4_K_M server used its
automatic settings. Both builds selected 16 slots and a 32-row mixed
limit on fresh and cached launches. After four tokens of a 48-token
stream we submitted a 481-token prompt for four greedy outputs.
Prompt caching was disabled. The comparison used the macOS ARM64
build of [llama.cpp b13363](https://github.com/ggml-org/llama.cpp/releases/tag/b13363)
(`3f380df20`) with 16 slots and 65,536 context tokens. Each arm ran
three pairs in each of two processes, reversing the launch order on
the second pass. All paired responses matched.

| Server | Incoming request | Existing stream, first to last token | Longest gap during overlap |
| --- | ---: | ---: | ---: |
| GoAI baseline | 2.423 s | 3.266 s | 146 ms |
| GoAI revised | 2.080 s | 2.924 s | 120 ms |
| llama-server b13363 | 1.914 s | 3.310 s | 1,571 ms |

The table shows medians across six pairs. The incoming request remained
faster on llama-server. Separate fixed-capacity tests with speculation
off reduced its mean time from 2.697 to 2.157 seconds with two active
decodes and from 2.695 to 2.359 seconds with four. Extending the same
strategy to eight active decodes changed incoming times by less than
1.2% in either direction at 65, 129, 257, 513 and 961 prompt tokens.
The scheduler therefore retains the full long-prompt limit above four.

## M2 Pro mixed Qwen projections (#1928)

On an M2 Pro with Go 1.27.5 and Qwen3.5-9B-Q4_K_M, we compared
`7e69f6942` with two changes. Wide Q4_K and Q6_K projections load four
activation tiles together. The 4096-to-64 Q8_0 gates at 16–32 rows
read quantized weights directly, removing 24 weight expansions and
their MPS multiplies per 32-row step. Separate Q4 scale-loading and
Q5_K packing experiments showed no consistent gain and were dropped.

One decode row shared each step with prompt rows. We took the median
of the last seven of ten steps, then the median across three processes
per build. At 32 rows the early measurement fell from 116.39 to
110.04 ms and the later one from 122.44 to 115.90 ms. At 16 rows it
fell from 75.88 to 71.05 ms. The eight-row control went from 50.72 to
50.85 ms. Decode logit hashes matched across all 15 paired samples,
including the 28-row partial tile.

For the HTTP replay, both automatic launches selected 16 slots and a
32-row limit, including after reloading calibration. We sent a 481-token
prompt for four greedy outputs after the fourth token of a 48-token
stream with prompt caching disabled. We ran three pairs per process,
then repeated in reverse server order. The macOS arm64 build of
[llama.cpp b13364](https://github.com/ggml-org/llama.cpp/releases/tag/b13364)
(`d525f61eb`) used 16 slots and 65,536 context tokens. All six response
pairs matched across servers. Values are medians across the pairs.

| Server | Incoming request | Existing stream, first to last token | Median gap during overlap | Longest gap during overlap |
| --- | ---: | ---: | ---: | ---: |
| GoAI baseline | 2.082 s | 2.934 s | 117.15 ms | 119.57 ms |
| GoAI revised | 1.974 s | 2.817 s | 110.23 ms | 112.94 ms |
| llama-server b13364 | 1.911 s | 3.305 s | 69.58 ms | 1,570.79 ms |

llama-server finished the incoming request 63 ms sooner and delivered
a shorter typical gap. GoAI finished the existing stream 488 ms sooner
and kept its longest pause shorter on this workload.

## Finding the largest feasible slot count (#1928)

On the M2 Pro with Go 1.27.5, we compared `c32c7b8ae` with a search
that checks the largest candidate first, rejects impossible minimum
layouts early and bisects the slot range when memory grows with slot
count. A fixed total context split across contiguous slots retains the
descending scan because integer division can change the total KV cost.

`BenchmarkFindPlanMemory` uses a synthetic Qwen MoE profile with
20.61 GiB of weights, 60 MiB of state per stream, 20 KiB per KV token
and 128 KiB of scratch per row. These are planner timings, excluding
model loading, calibration and generation. Values are medians of three
300 ms runs with a 512-row starting width.

| Budget and slot ceiling | Before | Revised | Allocations before / revised |
| --- | ---: | ---: | ---: |
| 24 GiB, 16, first candidate fits | 121 ns | 124 ns | 0 / 0 |
| 22 GiB, 64, reduced slot count | 7.15 µs | 1.18 µs | 135 / 12 |
| 19 GiB, 16, rejected | 29.34 µs | 5.15 µs | 542 / 78 |
| 19 GiB, 512, rejected | 790.28 µs | 5.18 µs | 15,422 / 78 |

An exhaustive scan agreed on acceptance and the selected layouts in
180 cases. When weights alone exceed the budget, the shortfall now
includes the minimum context. For example, with a budget 1 GiB below
the synthetic weights, the 32,768-token minimum required 1.81 GiB more.
The previous estimate of 1.18 GiB omitted almost the entire KV cache.

A separate `--calibrate only` check with the local Qwen3.6-35B-A3B
UD-Q4_K_M measured 21.06 GiB of available host RAM and 24.96 GiB of
available Metal memory. With the default 3.20 GiB margin, the minimum
4,096-token plan needed another 3.01 GiB. Free host RAM varies between
launches. CPU expert placement cannot increase available host RAM.

## Three-tile projections at 17–24 streams (#1928)

On the M2 Pro, adding a seventeenth row switches from two eight-row
activation tiles to three. At `1cb2b7e5d`, each lane read the three
tiles separately. The revised Q4_K and Q6_K mapped projections and
half-input Q5_K projections pack three pairs of half values into one
aligned 16-byte load with a zero fourth pair. They still evaluate only
three tiles. This adds 16 bytes of reusable scratch per input channel
at these widths. The same layout applies to three-tile chunks within
larger prompts. Tests compare all eight widths and split prompts with
16-row reference projections and check the output guard.

We used Go 1.27.5 and the Step 0 Qwen3.5-9B-Q4_K_M checkpoint
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Each process used 24 slots, 512 context tokens per slot and 8,192
shared KV tokens. Each stream started with a distinct 32-token prompt
and eight warmup steps before 32 timed greedy steps. The table shows
medians over three process pairs, reversing order in the last pair.
All nine paired hashes of generated IDs and final float32 logits matched.

| Active streams | Before, tok/s | Revised, tok/s | Median paired change |
| ---: | ---: | ---: | ---: |
| 16 | 206.37 | 206.70 | +0.20% |
| 17 | 149.45 | 167.93 | +12.37% |
| 24 | 201.23 | 225.24 | +11.90% |

For the HTTP replay we used 24 fixed slots, 12,288 total context tokens
and one four-token warmup. Then 24 simultaneous requests each sent
one distinct token ID and requested 64 greedy outputs with EOS ignored
and prompt reuse disabled. GoAI used calibration and speculation off.
The comparison ran the official macOS arm64 build of
[llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
(`7b923e60a`). GoAI shared its KV pool. llama-server used 512 tokens
per slot. The second pass reversed launch order.

| Server | First pass, tok/s | Second pass, tok/s |
| --- | ---: | ---: |
| GoAI baseline | 195.14 | 195.84 |
| GoAI revised | 219.33 | 218.51 |
| llama-server b13368 | 130.38 | 130.89 |

All 48 response hashes matched between GoAI builds. Each server
reproduced its own results. Three prompts per pass differed between
llama-server and GoAI. The 17-stream decode step still averaged about
101 ms at the median rate, above the 100 ms balanced admission limit.
These fixed-width runs do not establish automatic admission performance.

## Reusing Q6_K high bits and specializing the Q8_0 gate (#1928)

Compared with `0c252024a` on M2 Pro, the mapped three-tile Q6_K
projection now reads each high-bit word once for four bands. The
Q8_0 gate uses a compile-time block count for its existing 4,096-input
dispatch. The 2,048- and 8,192-input checks exercise the fallback.
In two opposite-order pairs of 17-row gate measurements, the median
of 13 passes over 48 projections fell from 45.60 to 38.36 µs and
from 50.63 to 40.94 µs per projection. All output hashes matched at
16, 17, 24 and 32 rows.

Changing DeltaNet threadgroup size from 64 to 32, 128 or 256 threads
changed 17-row timing by less than 1%. A partially unrolled Q4_K loop
reduced 16-stream decode from 206.68 to 186.72 tok/s despite a faster
isolated projection. Both experiments were dropped.

We repeated the three-tile decode protocol above on Qwen3.5-9B-Q4_K_M
with Go 1.27.5, reversing order in the middle process pair. All nine
paired token and final logit hashes matched.

| Active streams | Baseline tok/s | Revised tok/s | Median paired change |
| ---: | ---: | ---: | ---: |
| 16 | 206.68 | 207.05 | +0.42% |
| 17 | 168.02 | 169.76 | +0.98% |
| 24 | 224.99 | 227.13 | +0.95% |

At 17 streams the median rate corresponds to 100.14 ms per step.
The balanced 100 ms limit remains unchanged. The two HTTP passes
used the preceding replay protocol with 17 fixed clients and slots
and 8,704 total context tokens. GoAI rose from 163.39 to 164.10 tok/s
and from 160.77 to 161.16 tok/s. The run-to-run spread exceeded the
gain. [llama-server b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
(`7b923e60a`, macOS arm64) delivered 99.47 and 99.55 tok/s. All 34
GoAI response hashes matched the baseline. Two responses per pass
differed between GoAI and llama-server.

## Strided query copies and 4,096-channel RMSNorm (#1928)

On the M2 Pro, each Qwen3.5-9B attention layer extracts a 256-float
query from each 512-float query/gate row. With 17 streams and 16 heads
per stream this previously took 272 blits per layer. One compute grid
now copies those rows, reducing 2,176 blits to eight dispatches per step.
The M2 Pro path requires distinct buffers, at least 32 rows, widths
from 128 through 1,024 floats and 16-byte alignment of offsets, strides
and widths. Smaller, wider, in-place or unaligned copies retain blits.
The 4,096-channel Metal RMSNorm also keeps each lane's 16 input values
through the reduction, avoiding a second read.

Two opposite-order process pairs measured 12 copies per command
buffer, with two warmups and nine timed passes. At 272 × 256, median
GPU time per copy fell from 47.09 to 6.62 µs and from 49.17 to 5.33 µs.
All 48 paired hashes matched across the tested shapes. A 32 × 4,096
copy slowed from 7.30 to 8.85 µs on the first pass, so the final
dispatch excludes that width. A separate experiment combining residual
adds with Q4_K, Q5_K and Q6_K projections removed 64 dispatches but
showed no clear decode gain and was dropped.

The same three-pair Qwen3.5-9B-Q4_K_M decode protocol as above used
Go 1.27.5 and baseline `fec8fb73f`. All nine paired token and logit
hashes matched. Values are median aggregate tokens/s.

| Active streams | Baseline | Revised | Median paired change |
| ---: | ---: | ---: | ---: |
| 16 | 207.29 | 208.24 | +0.77% |
| 17 | 169.50 | 170.67 | +0.70% |
| 24 | 227.19 | 228.76 | +0.60% |

At 17 streams, all three revised processes averaged under 100 ms per
decode step. The median throughput corresponds to 99.61 ms. For the
17-client fixed-slot HTTP replay above, GoAI improved from 165.10 to
166.43 tok/s and from 164.72 to 166.54 tok/s. All 34 GoAI response
hashes matched. [llama-server b13369](https://github.com/ggml-org/llama.cpp/releases/tag/b13369)
(`e51bee5e5`, macOS arm64) delivered 99.56 and 99.48 tok/s. Two
responses per pass differed across servers.

Two more opposite-order GoAI pairs measured streaming delivery with
the same 17 fixed slots. Each client received 64 nonempty events for
64 output tokens. Taking the median of the 17 per-client median gaps,
the first pair improved from 102.91 to 102.14 ms and the second from
103.19 to 102.25 ms. All 34 streamed text hashes matched. The 100 ms
target is still open at the HTTP client. Fixed slots do not exercise
automatic admission.

## Masked greedy streaming and reusable Metal logits (#1928)

The 17-client replay sets `ignore_eos`. This excludes stop tokens from
the greedy search, so each step requests caller-owned logits. At
`f6e4c1255` this allocated a new 16.1 MiB buffer for 17 × 248,320
float32 scores. The decoder now hands off its scratch and takes back
at most one buffer on release. Outstanding results own independent
storage, including after decoder shutdown. Ordinary and mixed steps
share the same storage policy.

Metal now distributes each long row across up to 64 threadgroups
and merges their winners in shared memory on the CPU. Equal scores
choose the smaller token ID. Empty masks return −1. With Go 1.27.5 on
M2 Pro, two opposite-order pairs measured 19 calls per shape, dropping
four warmups and taking the median of 15. All 32 paired sets of IDs
matched over four widths and four batch sizes.

| Rows at vocabulary 248,320 | Baseline µs per batch | Revised µs per batch |
| ---: | ---: | ---: |
| 1 | 630.00 / 621.54 | 193.79 / 181.88 |
| 4 | 592.92 / 590.96 | 197.04 / 194.75 |
| 17 | 574.67 / 568.25 | 235.38 / 235.33 |
| 64 | 662.83 / 666.08 | 541.75 / 539.29 |

For Qwen3.5-9B-Q4_K_M we repeated the preceding fixed 17-slot
streaming test with three process pairs, reversing order in the middle
pair. Every request delivered 64 nonempty events, and all 51 paired
text hashes matched. Each value is the median of 17 per-client median
gaps in milliseconds.

| Pair | Baseline | Revised |
| ---: | ---: | ---: |
| 1 | 102.225 | 100.112 |
| 2 | 102.207 | 99.893 |
| 3 | 102.105 | 100.006 |

The revised median across 51 clients was 100.006 ms, still just over
the target. A shared mask for identical exclusions did not consistently
reduce the gaps and was dropped. Automatic admission was unchanged.

The two nonstreaming passes improved from 165.55 to 169.32 and from
165.00 to 168.42 output tok/s. All 34 GoAI response hashes matched.
[llama-server b13369](https://github.com/ggml-org/llama.cpp/releases/tag/b13369)
(`e51bee5e5`, macOS arm64) delivered 99.46 and 99.59 tok/s. Two
responses per pass differed across servers.

## Timing the shared prompt tile before standalone prefill (#1928)

At `eb64b7649`, calibration could spend almost its entire deadline on
a 256-row standalone median, leaving room for only eight prompt rows
in the mixed probe. Even a 32-row probe plus one decode row exceeded
the shared 32-row tile. For decoders that reserve space within that
tile, calibration now asks the scheduler for the usable prompt width
and measures that shared step first. On paged dense Qwen this is 31
prompt rows plus one active decode. Only complete medians are published.
Standalone measurements still lead the list for the weight-cache test.

We used Go 1.27.5, Transformers 5.27.1, the Apple M2 Pro and
Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
The short trace had 64 clients, 64 requests, 32 arrivals/s, seed 1867,
128 input tokens and 256 outputs each. All requests completed. Each
launch used fresh calibration, 22,528 shared tokens, a 9,216-token
request limit, a 256-row microbatch and a 2 GiB fit margin. The final
build ran the two slot settings in reverse order from baseline.

| Build | Slots | Calibration | Mixed prompt rows | Output tok/s | Median per-stream gap | Median time to first token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Auto 16 | 19.32 s | 8 | 169.82 | 77.33 ms | 29.14 s |
| Baseline | Fixed 64 | 19.21 s | 8 | 184.74 | 263.89 ms | 16.29 s |
| Revised | Fixed 64 | 14.31 s | 31 | 214.91 | 264.74 ms | 7.58 s |
| Revised | Auto 16 | 14.29 s | 31 | 187.33 | 77.27 ms | 24.03 s |

Automatic throughput improved 10.31% and fixed throughput improved
16.33%. The automatic-to-fixed ratio fell from 91.92% to 87.17%,
below the 95% target. Only automatic admission met the 100 ms floor
in this replay. The revised runs agreed on 60 of 64 response hashes
across the two slot counts. Baseline text hashes were not recorded.
The revised grid completed the shared median at 106 ms but lacked time
for a standalone median. The explicit microbatch remained in effect.

With default sizing, a separate `--calibrate only` launch measured
14.50 s of calibration versus 14.82 s on baseline. Three cached
invocations returned identical JSON with 16 slots, 262,144 context
tokens, 263,424 pool tokens, 512 standalone and 31 mixed prompt rows.
Four cached server launches interleaved with four calibration-off
launches added 46.84 ms at the median from process start to the first
successful `/props` response. The cached plans were identical. The
off launches selected four slots and their pool sizes varied with
available memory, so the delta includes differences in decoder setup.

## Sharing three-tile prompt tails (#1928)

At `94a409b7c` the scheduler split a prompt append and decode into two
forwards at 17–24 total rows. The earlier threshold predated aligned
three-tile loads. Paged dense Qwen3.5 now uses one forward for every
total up to 32 rows with at most 16 active decode rows. The limits for
contiguous KV, MTP and routed models are unchanged.

On M2 Pro with Go 1.27.5, the comparison used Qwen3.5-9B and 2B
Q4_K_M, 18 slots, 1,024 context tokens per slot and 8,192 shared tokens.
One prompt filled the remaining rows at totals of 17, 20 and 24, with
1, 2, 4, 8, 9, 12, 15 or 16 active decode rows. We used the median of
five steps after one warmup, reversing the execution order in a second
process. All 96 pairs agreed on the greedy IDs for the six steps and
the next token for every sequence, including the appended prompt.

| Model | Paired steps | Median time reduction | Range |
| --- | ---: | ---: | ---: |
| 9B | 48 | 18.57% | 5.91–31.90% |
| 2B | 48 | 17.51% | 8.37–29.79% |

For the 9B HTTP replay, 1, 2, 4 or 8 clients each requested 16 greedy
outputs. After their fourth token we sent one more prompt for four
outputs. Six combinations of stream count and prompt length ran twice,
in reverse server order on the second pass. Prompt reuse was disabled
and EOS ignored. Fixed runs used 16 slots and 16,384 total context
tokens with calibration and speculation off in GoAI. The comparator
was [llama-server b13370](https://github.com/ggml-org/llama.cpp/releases/tag/b13370)
(`864f14b86`, macOS arm64). All 12 incoming responses and 62 existing
streams matched across the three servers. Reported gaps are the longest
gap in the first existing stream during each overlap, then the median
across overlaps.

| Server | Median incoming latency | Median longest gap |
| --- | ---: | ---: |
| GoAI baseline | 417.50 ms | 113.29 ms |
| GoAI revised | 385.26 ms | 91.45 ms |
| llama-server b13370 | 1,131.35 ms | 258.90 ms |

Repeating with automatic GoAI settings, both builds selected 16 slots
and 31 mixed prompt rows on fresh and cached launches. Median incoming
latency fell from 420.77 to 387.83 ms and the median longest gap from
113.84 to 92.24 ms. All 74 response texts matched between GoAI builds.
These overlap tests do not measure throughput at 64-client saturation.

The 9B checkpoint matched the Step 0 SHA-256. The 2B checkpoint was
`aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`.

## Recycling recurrent checkpoints under cache pressure (#1928)

On Qwen3.5-9B-Q4_K_M a single recurrent snapshot occupies 52,690,944
bytes. Five fit under the 256 MiB checkpoint cap. At `787aaa17e` each
replacement discarded a Metal buffer and staged another zero-filled
array on the Go heap. The decoder now allocates new snapshots directly
on Metal and transfers storage from the oldest eligible checkpoint
when full. All snapshots on one decoder have identical dimensions.
The new owner writes the full recurrent state and convolution history.
Live context-shift snapshots remain private.

On the M2 Pro with Go 1.27.5, three process pairs used 16 slots and
4,096 shared KV tokens, reversing order for the middle pair. Each slot
decoded one distinct token before five passes saving the same prompts
in slot order. After the first pass, 12 of the 16 saves per pass
replaced a checkpoint. To check restoration, we advanced all slots,
released them, resumed the last checkpoint with a different token and
hashed every output logit. All six hashes matched.

| Per 16-slot pass | Baseline | Revised |
| --- | ---: | ---: |
| First pass, median | 102.40 ms | 33.17 ms |
| Warm pass, median of process medians | 67.28 ms | 9.29 ms |
| Warm Go heap bytes allocated, median | 632,291,968 | 352 |
| Retained checkpoint bytes | 263,454,720 | 263,454,720 |

The Step 0 9B checkpoint and Transformers 5.27.1 short trace used 64
clients, 32 arrivals/s, seed 1867, 128 input and 256 output tokens per
request. Both fresh plans chose 16 slots and 31 mixed prompt rows under
the preceding 22,528-token pool settings. The revised server ran first.
All 64 paired text hashes matched. Both runs reused 5,952 tokens. Output
throughput was 187.34 tok/s before and 187.78 after. This single pair
does not establish a sustained throughput improvement.

For higher turnover, two processes per server each ran six waves of
16 simultaneous requests with prompt caching enabled, 16 fixed slots
and 8,192 total context tokens. Each request used eight input IDs
with a unique first token and two greedy outputs, ignoring EOS. GoAI
used calibration and speculation off. The second pass reversed launch
order. We measured wall time through the last response in each wave.

| Server | First wave in each process | Median of ten subsequent waves |
| --- | ---: | ---: |
| GoAI baseline | 741 / 729 ms | 669.36 ms |
| GoAI revised | 657 / 1,343 ms | 603.72 ms |
| llama-server b13372 | 1,134 / 1,050 ms | 927.85 ms |

The revised warm median fell by 9.81%. Its second process had a slower
first wave, so this result only supports a warm latency improvement.
All 192 GoAI responses matched the baseline, including warmups.
[llama-server b13372](https://github.com/ggml-org/llama.cpp/releases/tag/b13372)
(`571cefad8`, macOS arm64) matched 190 of 192 responses.

## Batched logits and native scratch growth (#1928)

At `290e79de1`, growing a logits buffer staged a zero-filled float32
slice on the Go heap before uploading it. Growable buffers now use
the backend's native zero allocator when present. The fallback still
uploads a zero-filled slice. An existing buffer large enough for the
request is reused without clearing it.

On M2 Pro with Go 1.27.5, the Step 0 Qwen3.5-9B-Q4_K_M vocabulary
had 248,320 entries. For each width we allocated a fresh logits
buffer after a Go collection and measured the allocation call, Go
heap bytes allocated and the Metal allocation delta. Values are
medians across three processes per build.

| Rows | Before | Revised | Go heap bytes before | Go heap bytes revised | Metal bytes, both |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.25 ms | 0.99 ms | 15,892,504 | 24 | 15,892,480 |
| 64 | 7.70 ms | 3.61 ms | 63,569,944 | 24 | 63,569,920 |
| 256 | 27.57 ms | 14.41 ms | 254,279,704 | 24 | 254,279,680 |
| 512 | 49.58 ms | 27.95 ms | 508,559,384 | 24 | 508,559,360 |

The 512-row measurement allocated logits only. In a separate decoder
with 16 slots and 4,096 shared tokens, active rows grew through 1, 2,
4, 8 and 16 and stayed at 16 for three further steps. The first
16-row step allocated 18,265,616 Go heap bytes before and 267,840
after. All six process hashes of generated IDs and final float32
logits matched. These measurements concern growth, not steady-state
throughput.

The planner now includes a full multi-row buffer alongside the resident
single row when sizing workspace. For 512 rows the Qwen example needs
509,905,536 bytes including fixed scratch, above the old 128 MiB
reserve. The reserve still covers smaller batches. Embedded MTP also
accounts for separate draft and verification rows within its 48-row
limit. Boundary tests exercise exact and one-byte-short paged and
contiguous budgets and the per-buffer Metal byte limit.

With `GOAI_MODEL_MEMORY_ROOT` pointing to the local models directory,
`TestMappedMetalMemoryProfile` compared initial Metal allocation deltas
for 31 GGUF checkpoints. The largest relative error was 0.41% on
`tiny-Q4_0.gguf`. System pageouts stayed at 275,819. This construction
test excludes lazy buffers and does not establish full-context fit.

## Separate draft prefill limits (#1877)

At `0f788e0a1`, llama.go accepted `--spec-draft-n-ubatch` but the draft
processed up to 512 prompt tokens per pass regardless of the option.
The scheduler now fills the draft cache in bounded chunks and reuses
its token staging slice. The planner reserves scratch for the same
limit. Zero inherits the target prefill chunk, capped at 512 rows and
the draft context length.

On an M2 Pro with Go 1.27.5, we served Qwen3-8B-Q4_K_M with
Qwen3-4B-Instruct-2507-Q4_K_M as the draft. The servers used one slot,
2,048 context tokens, greedy sampling, no prompt reuse, three draft
tokens per step and a zero draft probability threshold. GoAI calibration
was off. Each process received four distinct 258-token prompts for 16
outputs each. We excluded the first request per process from elapsed
times and included it in output comparisons.

| Server | Draft row limit | Planned draft reservation | Warm median |
| --- | ---: | ---: | ---: |
| Baseline GoAI | 64 requested, ignored | 2.82 GiB | 2.440 s |
| Revised GoAI | 512 inherited | 2.82 GiB | 2.436 s |
| Revised GoAI | 128 | 2.75 GiB | 2.363 s |
| Revised GoAI | 64 | 2.74 GiB | 2.252 s |
| Revised GoAI | 32 | 2.74 GiB | 2.304 s |
| llama-server b13372 | 64 | — | 2.139 s |

The 64-row comparison used two processes per server in opposite order.
The final GoAI build repeated the 64-row setting twice and each other
limit once. All 20 responses in that sweep matched baseline text and
accepted/rejected prediction counts. The 64-row setting reduced warm
median time by 7.7% on this workload. [llama-server b13372](https://github.com/ggml-org/llama.cpp/releases/tag/b13372)
(`571cefad8`, macOS arm64) was faster and matched six of eight texts.
The reservation is a planning estimate, not peak resident memory.

## Short tiles for partial Qwen3 prefill (#1877, #1928)

At `7dac6ad6a`, a 258-token request left 257 tokens for the first
cache-only target pass. A partial batch at that width expanded the
mapped weights. On M2 Pro, the dense Qwen3 decoder now uses 64-row
tiles for a single fresh cache-only prompt of 129–511 rows when the
width is not divisible by 64. The first gate must be a mapped Q4_K
matrix with at least 2,048 inputs and 4,096 outputs. Cached expansions,
LoRA, continuing sequences and batches that request predictions keep
their existing paths. A 512-row pass was faster intact on both models.

On Go 1.27.5 we used one paged slot with a 4,096-token pool. We timed
each width twice per layout, reversing order on the second pass. For
each length we compared the mean of the two calls and then took the
median reduction across the 14 changed lengths per model.

| Q4_K_M model | Median reduction | Range | Largest relative L2 change in next logits |
| --- | ---: | ---: | ---: |
| Qwen3-8B | 16.80% | 5.86–30.86% | 0.0543% |
| Qwen3-4B-Instruct-2507 | 13.49% | 4.54–25.24% | 0.0428% |

All 28 next-token choices matched. Different projection widths can
change rounding and could change a near-tied choice on other prompts.
The tests also compare the decoder's continuation after automatic
tiling with explicit 64-row chunks for contiguous and paged KV.

Repeating the 258-token speculative HTTP workload above with a 64-row
draft limit gave the following results. Each server ran two processes
with four prompts each. The warm median excludes the first request
per process. The final GoAI and llama.cpp launches ran in opposite
orders on the two passes. The baseline was measured earlier in the
same session.

| Server | First request per process | Warm median |
| --- | ---: | ---: |
| GoAI baseline | 2.637 / 2.621 s | 2.274 s |
| GoAI revised | 2.176 / 2.954 s | 1.878 s |
| llama-server b13373 | 1.979 / 1.936 s | 2.138 s |

Warm latency fell 17.4% versus baseline and was 12.2% lower than
[llama-server b13373](https://github.com/ggml-org/llama.cpp/releases/tag/b13373)
(`677fdb7db`, macOS arm64). The first request was slower than llama-server
on both passes. All eight GoAI responses matched baseline text and draft
acceptance counts. Six of eight matched llama-server text. An experiment
using the final draft prefill to predict the first proposal gave a
smaller gain and was dropped.

### Draft prompt reuse on M2 Pro (#1877)

With prompt caching enabled, the separate draft decoder now reuses its
own verified prefix. It skips publication on errors and when generation
stops before the scheduler trims unverified guesses. The API's cached
token count still measures the target.

Go 1.27.5, baseline `66011b6ab`, Qwen3-8B and Qwen3-4B-Instruct-2507
Q4_K_M, one Metal slot, 2048 context, draft-simple with maximum 3,
p-min 0 and draft microbatch 64. GoAI calibration was off. Send four
258-token prompts twice each in order, streaming 16 greedy tokens via
`/v1/completions` with `cache_prompt=true`. For prompt i in 0..3, token
j is `1000 + (17*j + (j >= 240 ? i : 0)) % 1000`. Time from request
start to first nonempty text and to stream end. Two serial passes in
opposite server order, excluding an initial overlapping trial.

| Server | Exact repeat, first / total ms (n=8) | Changed suffix, first / total ms (n=6) |
| --- | ---: | ---: |
| GoAI baseline | 560 / 1244 | 707 / 1355 |
| GoAI revised | 103 / 787 | 302 / 963 |
| [llama-server b13373](https://github.com/ggml-org/llama.cpp/releases/tag/b13373) | 62 / 818 | 160 / 1036 |

Medians exclude each process's first request. Cold first-token times
were 2141/1439 ms baseline, 1476/2129 ms revised and 1433/1432 ms for
llama-server. All 16 GoAI texts and usage reports matched baseline.
Only 8 texts matched llama-server, so total times include different
generation paths. llama-server retained the first-token lead.

### First text on full draft cache hits (#1877)

On Metal the separate draft decoder can retain the final prompt token
when its KV matches the entire prompt. The target emits the first token
alone and speculation resumes with that token. Deferring drafting for
cold prompts as well left a 587 ms pause between the first two text
events in one trial, so misses retain the existing schedule.

Same hardware, toolchain, models and streaming settings as above.
Compare `577154efd` with the revised scheduler and the latest macOS
arm64 llama-server b13373. Repeat the synthetic run above twice per
server. Also run two passes with four text prompts, each sent twice
consecutively (France's capital, Go slice reversal, matrix tiling and
compiler loop optimization). Each row below reports medians over the
eight repeats of a workload. Times in milliseconds are measured from
request start to the first nonempty text event, second such event and
stream end. Events can arrive together in a verification burst.

| Server | Synthetic first / second / end | Natural language first / second / end |
| --- | ---: | ---: |
| GoAI baseline | 103 / 205 / 795 | 100 / 101 / 631 |
| GoAI revised | 32 / 134 / 717 | 31 / 131 / 578 |
| llama-server b13373 | 62 / 190 / 817 | 60 / 187 / 720 |

All 32 GoAI texts matched baseline. Draft counts changed on repeats.
The second event arrived later on natural-language repeats, and some
individual completions slowed. For the ten repeats with identical text
across servers, median total times for GoAI and llama-server were 702
and 931 ms on synthetic inputs (n=4), 560 and 739 ms on text (n=6).
On the first of each pair, llama-server still returned text earlier
(160 vs 303 ms synthetic, 103 vs 194 ms natural language).

### Short uncached draft prompts on M2 Pro (#1877)

For a single greedy draft request starting at position zero, the target
can predict the first token in its prefill pass. The draft then catches
up in one batch. This uses the mapped dense Qwen3 Q4_K short-tile policy
on M2 Pro. The whole prompt must fit the 64-row tile, target token and
prefill budgets, and any explicit draft prefill limit. Longer prompts
keep the existing schedule to bound the pause after first text.

Go 1.27.5, baseline `93b8312fe`, same Qwen3 8B/4B pair and streaming
settings as above. Run each server twice in reversed order on the four
text prompts above and on prompts of 4, 16, 32 and 64 tokens (token j
of prompt i is `1000 + (17*j+i) % 1000`). Send each prompt twice.
The table reports the first request of each pair, including process
starts, with zero cached tokens and 16 output tokens. Values are median
milliseconds to first text, second text and stream end (n=8 per cell).

| Server | Synthetic | Natural language |
| --- | ---: | ---: |
| GoAI baseline | 280 / 380 / 974 | 196 / 197 / 741 |
| GoAI revised | 112 / 272 / 872 | 65 / 200 / 666 |
| [llama-server b13373](https://github.com/ggml-org/llama.cpp/releases/tag/b13373) | 137 / 305 / 1022 | 103 / 259 / 779 |

All 32 GoAI texts and target cache counts matched baseline, including
repeats. On the ten initial requests with identical text across servers,
median first text / total was 87 / 718 vs 133 / 959 ms for synthetic
inputs and 65 / 688 vs 105 / 787 ms for natural language. The first
two text events now arrive farther apart. Two of four fresh GoAI
processes needed 750–756 ms for first text, versus 57–112 ms across
all four llama-server starts. Repeated synthetic inputs also trailed
llama-server on first text (68 vs 54 ms).

### M2 shader compilation on first use (#1877)

Sampling the M2 Pro server during a 752 ms first response showed 465
samples in Metal source compilation under `short_prefill_pack`. The
original library included the full set of flash attention and dense
matrix specializations. The three libraries now share the same fragment
layout. A short quantized projection with at least 32 rows and both
dimensions at least 2048 starts flash compilation in parallel. This can
compile attention speculatively if the caller only needs a projection.

All 30 entry points matched the original library. In five rotated
source compilation trials, median times were 668 ms for the original,
114 ms for prefill alone, 76 ms for dense alone, and 615 ms serial or
497 ms parallel for prefill plus flash. Each trial appended a unique
comment to the Metal source to force a fresh compile without clearing
the system cache. Only benchmark binaries included this instrumentation.

Go 1.27.5, baseline `ec29ec237`, same Qwen3 8B/4B configuration as
above, four greedy outputs. Three alternating fresh processes per build
and input, polling health every 15 ms. The first request used either
"The capital of France is" or the first 258-token synthetic prompt
above. Each process also handled one follow-up. Medians in milliseconds
with forced source compilation follow.

| Input | Build | Launch to ready | Request to first text | Launch to first text |
| --- | --- | ---: | ---: | ---: |
| 5 tokens | Baseline | 213 | 748 | 964 |
| 5 tokens | Revised | 216 | 198 | 413 |
| 258 tokens | Baseline | 216 | 2086 | 2303 |
| 258 tokens | Revised | 214 | 1956 | 2172 |

All 12 paired texts and usage reports matched. The short follow-up
went from 65 to 72 ms and the long follow-up stayed near 301 ms.
With ordinary system caches the revised server took 47–48 ms after
readiness for the short input in two runs and 1375–1950 ms for the
long input in three. [llama-server b13373](https://github.com/ggml-org/llama.cpp/releases/tag/b13373)
took 65–73 and 1383–1441 ms respectively. The long outputs differed,
and the system cache state varied between launches.

### Single-stream greedy prefill without a draft model (#1928)

On the M2 Pro, the mapped Qwen3 Q4_K path can sample the first token
from the final prefill row even without a separate draft model. This
requires one active request, a whole prompt within the short tile and
the scheduler budgets, and greedy sampling without scores or logit bias.
Prompt lookup starts on the following step. A combined prefill never
contributes a standalone decode timing sample.

Go 1.27.5, baseline `b3496b570`, Qwen3-8B-Q4_K_M with the Step 0 SHA-256
verified. Replay the four natural-language prompts above and synthetic
prompts of lengths 4, 16, 32 and 64 (token j of prompt i, i = 4…7,
is `1000 + (17*j+i) % 1000`). Send each set twice per process, two
processes per configuration, 16 greedy outputs, streaming with prompt
reuse disabled. Only port, model and alias were supplied to the default
servers. GoAI selected 16 slots and 40,960 context tokens per request.
The fixed arm used `-np 1 -c 2048 --calibrate off --speculative off`.
Medians over 32 requests follow. Decode rate excludes first text.

| Configuration | First text ms | End ms | Decode tok/s |
| --- | ---: | ---: | ---: |
| Baseline default | 90.16 | 525.38 | 34.48 |
| Revised default | 64.14 | 502.77 | 34.27 |
| [llama-server b13373](https://github.com/ggml-org/llama.cpp/releases/tag/b13373) default | 83.61 | 547.93 | 32.28 |
| Baseline fixed | 90.94 | 527.05 | 34.42 |
| Revised fixed | 64.70 | 502.67 | 34.27 |

All 64 GoAI texts and usage reports matched baseline. For the 28 default
responses with identical text across servers, median first text / end
was 64 / 503 ms for GoAI and 84 / 548 ms for llama-server. The small
decrease in decode rate was outweighed by earlier first text here.

Two one-output sweeps from 2 through 65 input tokens found one slower
length in the initial variant. At 33 rows the mapped projection split
a full 32-row batch, increasing first text from 133 to 150 ms. Keeping
that case on standalone decode brought it to 129 ms. All 128 first
tokens in the final sweeps matched baseline. A separate 16-request
boundary replay with 16 outputs also matched text and usage.

For a separate retention check, alternate automatic and `--parallel 1`
launches in both orders with the four natural prompts and 64 greedy
outputs. Median decode rates over eight requests per arm were 34.03 vs
34.07 tok/s with speculation off (99.89%) and 34.09 vs 34.14 with auto
(99.87%). All 16 pairs matched text. The automatic shared KV budget
varied from 66,688 to 69,792 tokens across these launches. This check
covers only the affected short-input path on Qwen3-8B.

### Cached KV capacity after a transient memory peak (#1928)

The Qwen3-8B run for #2178 recorded an initial pool of 62,880 tokens,
a peak of 70,784, then live fits of 65,760, 65,728, 67,328, 69,792,
66,688, 67,744 and 66,880. Saving the peak left the planner unable
to reuse that preference on any of the next seven starts.

On M2 Pro with Go 1.27.5, replaying those budgets with the Step 0
Qwen3-8B model profile, 16 slots and 512 scratch rows produced seven
changes after the peak at `e267b50f8` and zero with the revised planner.
The new preference was 65,312 shared tokens. The tradeoff was 5,472
tokens below the peak while retaining the full 40,960-token context.
Median CPU time for the eight preference checks across three benchmark
runs rose from 72 to 979 ns with zero allocations in both builds.

Once the trained context fits, a gain above the stability threshold
leaves three quarters of that threshold as headroom, at most 768 MiB
before page rounding. The live fit wins if the smaller pool would lose
a full request, accounting for the final page of each sequence. A lower
live budget still takes precedence.

In separate live launches using isolated caches, both builds returned
one identical plan across four cache hits per build. The revised server
calibrated in 14.727 s, then returned the same 58,336-token shared pool
with 16 slots and 40,960 context across all four starts. Launch to the
first successful /props took 184–198 ms including model startup. All
ten baseline and revised requests returned the same four-token text.

## Paged Q8 on Apple M2 Pro, 2026-12-16

With Go 1.27.5, two parallel slots and a 768 MiB pool, the server
reported these capacities for Q4_K_M weights. Calibration and speculation
were off to isolate storage. Pool sizes round down to whole pages.

| Model | F16 tokens | Q8 tokens |
| --- | ---: | ---: |
| Qwen3-8B | 5,440 | 10,272 |
| Qwen3.5-9B | 24,576 | 46,240 |
| Gemma 3 1B IT | 30,240 | 56,928 |

For each model and format, two concurrent 97-token prompts each reused
96 tokens on replay. The eight greedy output tokens matched across formats
in these samples. Quantization can still change generation. A separate
calibration regression test retained a 65,536-token Q8 preference where
F16 accounting had reduced it to 40,960.

Selecting recorder methods across 36 layers went from 36 allocations
(864 bytes) to zero in both formats. Median dispatch time over three
350 ms runs fell from 366 to 69 ns for F16 and 357 to 65 ns for Q8.
This microbenchmark excludes GPU execution. Concurrent GPU activity
prevented a controlled end-to-end throughput comparison.

### Independent draft KV storage on M2 Pro (#1877)

Go 1.27.5, baseline `5b20a5b78`, Qwen3-8B target and Qwen3-4B-Instruct-2507
draft, both Q4_K_M. The baseline refused `-ctkd q8_0 -ctvd q8_0`.
With a fixed 20 GiB planner budget, one slot and draft microbatch 64,
the two draft formats reserve the following bytes including weights,
scratch and KV. These are planner reservations, not measured residency.

| Draft context | F16 (144 KiB/token) | Q8 (76.5 KiB/token) |
| ---: | ---: | ---: |
| 4,097 | 3,246,063,616 | 2,965,307,908 |
| 32,768 | 7,473,774,592 | 5,208,854,528 |

For each combination of F16 and Q8 target and draft, run draft-simple
with one slot, calibration off, prompt caching on and draft microbatch
64. Send 63, 63, 97 and 97 tokens in order, token j equal to
`1000 + (17*j) % 1000`, requesting 16 greedy tokens each time. Repeat
at context limits 257 and 4,097 with target microbatches 64 and 512
respectively. All 32 drafted responses matched the corresponding
target-only text. Each group of four accepted 43 predictions. F16
rejected 10 and Q8 rejected 13. GPU contention precluded a speed claim.

### One vocabulary scan during server startup (#1928, #1877)

On M2 Pro with Go 1.27.5, baseline `321bc3406` searched the vocabulary
up to eight times for infill markers in addition to the stop-token scan.
The server now resolves both in one pass. The last valid metadata key
still takes priority, followed by the first matching vocabulary ID.
A differential test matched all infill and stop IDs on 10,000 seeded
combinations of aliases, missing markers and metadata overrides.

Median time in `modelConfig` on already-open Q4_K_M checkpoints, four
300 ms samples per build in opposite process orders, including tokenizer
construction. All four models returned identical IDs before and after.

| Checkpoint | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Qwen3.5-9B | 32.08 | 18.35 |
| Qwen3-8B | 18.24 | 10.17 |
| Qwen2.5-Coder-7B-Instruct | 18.51 | 9.88 |
| Gemma 3 1B IT | 28.89 | 15.32 |

For Qwen3.5-9B (Step 0 checkpoint), launch through the first successful
`/props` response took 192.77 ms before and 177.87 ms after with a
calibration cache hit, or 187.12 ms and 173.14 ms with calibration off.
These are medians of ten launches per setting and build, alternating
order with separate cache directories. Flags were `-np 4 -c 16384 -ub 256
--speculative off --no-mmproj`. Fresh calibration took 15.218 s on the
revised build. The cached-start delta was 4.74 ms.

The baseline produced five distinct cached plan reports because their
reasons included fluctuating available memory. All ten revised reports
were identical. Calibrated paged plans report the selected KV budget
including when explicitly sized. Startup still prints live memory, and
the planner still checks each allocation against current headroom.

### Shifting DeltaNet history during decode (#1928)

In the Metal kernel for independent decode rows, each lane now moves
the previous activation into the history row it just consumed. For
four taps this reads three history rows instead of five. Each slot
appears at most once in the batch. A reset still clears old history,
and prompt spans still use an immutable prefix.

On M2 Pro with Go 1.27.5, compare `26fd3e2cd` with the single-pass loop
and a hand-unrolled four-tap alternative. Each process ran five sweeps
with 16 key heads, 32 value heads, head width 128 and four taps.
For each width, take the median Metal command duration per dispatch
over 15 commands of 48 preparations after four warmups. The table
reports medians across 15 sweeps per variant in three process orders.
All query, key, value and history hashes matched.

| Rows | Baseline µs | Single pass µs | Unrolled µs |
| ---: | ---: | ---: | ---: |
| 1 | 15.19 | 15.32 | 15.09 |
| 4 | 15.61 | 15.57 | 15.63 |
| 8 | 15.82 | 16.05 | 16.38 |
| 16 | 18.32 | 17.38 | 18.12 |
| 17 | 21.50 | 19.17 | 22.69 |
| 24 | 31.72 | 27.18 | 36.85 |
| 32 | 26.46 | 24.27 | 24.85 |
| 64 | 48.17 | 45.54 | 50.21 |

Short trials favored unrolling, but longer sweeps reversed the result
at 17 and 24 rows. We kept the generic loop. Separate experiments with
Q4_K scale loads, Q5_K and Q6_K bit shifts and Q6_K low-word reuse
showed no consistent decode improvement and were dropped.

Two opposite-order process pairs on the Step 0 Qwen3.5-9B-Q4_K_M
checkpoint used 24 slots, 512 context tokens per slot and 8,192
shared KV tokens. Each stream started with a distinct 32-token prompt,
then eight warmup and 32 timed greedy steps. All six pairs matched
token IDs and final float32 logits bit for bit. Mean aggregate decode
rates at 16, 17 and 24 streams changed from 209.52, 170.55 and 228.91
to 209.39, 170.62 and 228.91 tokens/s. These differences are below
0.1% and show no clear end-to-end gain.

### Sharing several prompt steps with active decodes (#1928)

At `2cbf1f47e`, with eight active decodes and 48 pending prompt rows,
the first 32 prompt rows ran separately from decode, then the remaining
16 shared a forward. Two shared steps of 24 prompt rows each save one
forward. With 5–16 active decodes, the scheduler now compares how many
steps the longest pending prompt needs at each width. It shares long
appends when the narrower width fits the same number of steps. For
49 rows and a 32-row limit, the scheduler still uses all 32 rows first.
The rule for up to four active decodes and the existing short-tail
behavior are unchanged.

On M2 Pro, Go 1.27.5, Step 0 Qwen3.5-9B-Q4_K_M, start N greedy
12-token streams with “The capital of France is”. As soon as every stream has
delivered four tokens, submit a four-output request containing P+1
input token IDs. Readers keep consuming throughout the overlap.
The last input token supplies the first prediction. For case i and
zero-based position j, use ID `1 + (19*j + 3 + i) % 2048`. Disable
prompt caching and ignore EOS. Warm up with (8,48) at i = -1. The ten
(N,P) pairs in order are (5,40), (6,52), (8,33), (8,48), (8,72),
(10,44), (12,40), (15,34), (8,64) and (8,96).

Two processes per server, reversing order on the second pass, used
16 slots and 16,384 total context tokens. GoAI used its shared pool,
calibration off and speculation off. The macOS arm64 release of
[llama.cpp b13378](https://github.com/ggml-org/llama.cpp/releases/tag/b13378)
(`db1abdd89`) used full Metal offload, flash attention and 1,024 tokens
per slot. The table gives median incoming latency and the median of
the longest inter-token gap across all existing streams in each case.
All 20 incoming texts and 176 existing streams matched across servers.

| Server | Incoming (ms) | Longest gap (ms) |
| --- | ---: | ---: |
| GoAI baseline | 639.31 | 152.41 |
| GoAI revised | 600.55 | 113.55 |
| llama-server b13378 | 879.18 | 355.43 |

Repeating the overlap cases with automatic GoAI settings and separate
warm calibration caches, both builds chose 16 slots and 31 mixed
prompt rows. Available memory allowed between 205,984 and 239,264 pool
tokens. Median incoming latency fell from 641.53 to 601.82 ms. The
median longest gap fell from 152.33 to 111.75 ms and the single longest
revised gap was 118.49 ms. All 196 texts matched. An initial harness
paused readers at token four, inflating gaps. The results above use
continuous readers throughout.

The 64-client short trace still falls short of the throughput goal.
With Transformers 5.27.1, seed 1867, 32 arrivals/s, a 22,528-token
pool, 9,216 per request, 256-row microbatch and 2 GiB fit margin,
both fresh launches completed all 64 requests of 128 input and 256
output tokens. Both reused 5,952 tokens. Automatic admission selected
16 slots and achieved 187.92 output tokens/s with 77.22 ms median
per-stream ITL. Fixed 64 achieved 215.72 tokens/s with 264.84 ms ITL.
That puts automatic throughput at 87.11% of fixed 64 in this pair.
60 of 64 response hashes matched between widths.

### Grouping DeltaNet prompt histories on Metal (#1928)

At `3098e359d`, each recurrent layer switched from compute to copies
and back for every prompt span. A short append also copied through
temporary storage. The new path prepares all independent slots before
updating any prompt history. A Metal dispatch updates up to 256 slots
in place, one lane per four channels. The recurrent scans can run
independently of these writes. The single-token decode path still
updates its own history during preparation.

On Apple M2 Pro with Go 1.27.5, two opposite-order process pairs used
the Qwen3.5-2B and 9B Q4_K_M checkpoints identified above. Each process
used 16 slots, 512 context tokens per slot and 8,192 pool tokens. Assign
slots in reverse order. Time one fresh cache-only prefill and one append
of the same length, then read all logits after one more token and release
the slots. Use the median of four repetitions after one warmup, then
average the two process medians. Times below are in milliseconds. The
uneven case cycles through one, two, three and four rows per slot.

| Model | Slots × rows | Fresh before | Fresh after | Append before | Append after |
| --- | --- | ---: | ---: | ---: | ---: |
| 2B | 1 × 32 | 29.45 | 29.09 | 29.91 | 29.11 |
| 2B | 4 × 8 | 29.86 | 29.31 | 31.58 | 29.46 |
| 2B | 16 × 2 | 38.03 | 31.72 | 43.00 | 34.33 |
| 2B | 16 × 8 | invalid | 112.21 | invalid | 114.59 |
| 2B | 16 × 16 | 192.49 | 185.73 | 197.99 | 188.88 |
| 2B | 16 × uneven | 49.72 | 43.29 | 53.74 | 45.94 |
| 9B | 1 × 32 | 98.30 | 98.09 | 98.80 | 98.81 |
| 9B | 4 × 8 | 99.55 | 98.87 | 102.52 | 100.52 |
| 9B | 16 × 2 | 112.03 | 103.12 | 122.73 | 109.24 |
| 9B | 16 × 8 | 450.38 | 442.28 | 460.58 | 449.29 |
| 9B | 16 × 16 | 954.18 | 949.22 | 965.05 | 958.42 |
| 9B | 16 × uneven | 175.26 | 165.07 | 186.66 | 171.93 |

The 2B baseline returned NaN for every one of 3,973,120 logits after
growing from 16 × 2 to 16 × 8 in this sequence. Running 16 × 8 on a
fresh decoder produced finite scores. The revised path matched that
fresh reference bit for bit in both sweeps and matched the baseline
hashes for all other cases. The regression test reproduces the failure
with `GOAI_TEST_PAGED_QWEN_GGUF` set to the 2B checkpoint. Grouping
the existing commands alone also avoided the failure. These experiments
do not isolate the underlying cause of the NaNs.

Repeating the preceding 64-client short trace with Transformers 5.27.1,
fresh calibration took 14.259 s and chose 16 slots and 31 mixed rows.
All 64 response hashes matched the prior automatic run. The server
reused 5,952 tokens, delivered 188.29 output tokens/s and measured
77.15 ms median per-stream ITL. The earlier run delivered 187.92
tokens/s. One replay does not establish a sustained throughput gain.

### First-token and lone-stream Qwen3.5 execution (#1928)

On the M2 Pro, paged dense Qwen3.5 can now sample from the last row
of an uncached short greedy prompt. This uses the existing mapped
Q4_K tile policy. The complete prompt must fit within both the prefill
and scheduler budgets. Prompt reuse still checkpoints the recurrent
state before the last token. Draft models, MTP, LoRA, sampling with
penalties or bias, and logprobs retain their separate paths.

Compare with `115b6f0ed` using Go 1.27.5. For each input length n
from 2 to 65, send IDs `1000 + (17*j+n) % 1000` for zero-based j
and request one greedy output with prompt caching disabled. Use one
slot, 2,048 context tokens, calibration off and speculation off.
The first candidate combined 49 rows. Across six 9B requests per
build in opposite process orders, median latency at that width rose
from 203.89 to 214.26 ms. Keeping the 48-row tile and one ordinary
decode avoids this regression. The existing 33-row exception also
applies. With these boundaries the Qwen3.5-2B and 9B Q4_K_M F16 KV
sweeps and the 9B Q8 KV sweep matched baseline text and usage in
all 192 requests.

A second change lets the active row count select concurrent Metal
projection recording for a lone stream even with multiple slots
reserved. Wider batches on those decoders keep serial recording.
To isolate this change, reserve 16 slots and 8,192 total context
tokens with speculation and calibration off. Run the four natural
prompts from the single-stream test above for 64 greedy outputs,
twice in opposite process order. On 9B, median decode rate over
eight requests per build rose from 31.58 to 32.03 tokens/s. All
eight texts and usage reports matched.

For the default server comparison, repeat the four natural prompts and
four synthetic lengths (4, 16, 32, 64) from the Qwen3-8B experiment
above twice per process. Each request streams 16 greedy outputs with
prompt caching disabled. Only the model, port and alias were supplied
at launch. Two processes per build ran on the same M2 Pro, with the
final recorder revision measured after the baseline and comparator.
GoAI chose 16 slots and llama-server chose four. The table gives
medians over 32 requests. Decode throughput excludes first text.

| Qwen3.5-9B Q4_K_M | First text ms | End ms | Decode tok/s |
| --- | ---: | ---: | ---: |
| GoAI baseline | 93.88 | 568.42 | 31.64 |
| GoAI revised | 66.79 | 536.64 | 32.03 |
| [llama-server b13378](https://github.com/ggml-org/llama.cpp/releases/tag/b13378) | 159.50 | 671.48 | 29.31 |

All 32 response texts matched across the three builds. GoAI's usage
reports matched baseline. Four included prompt lookup prediction
counts absent from llama-server. The macOS arm64 comparator reported
revision `db1abdd89`.

Interleaving the revised default and `--parallel 1` in both orders
with four natural prompts and 64 greedy outputs gave the following
median decode rates over eight requests per arm. All 16 pairs matched
in both text and usage.

| Speculation | Automatic tok/s | One slot tok/s | Retained |
| --- | ---: | ---: | ---: |
| Off | 31.91 | 31.98 | 99.77% |
| Auto | 32.08 | 32.14 | 99.81% |

With caching enabled, a separate 16-request replay matched baseline
text and usage. Six of eight immediate repeats reused all but the last
prompt token. The 32- and 64-token repeats reported zero cached tokens
on both builds. A separate default Qwen3.8-27B calibration attempt
needed another 2.76 GiB at 19.03 GiB host availability and a 3.20 GiB
margin. The retention measurements above cover Qwen3.5-9B only.

### Reusing Qwen3.5 prompt tails after generation (#1928)

At `d33f3476a`, finishing a response added complete generated KV pages
to the shared index. For a 64-token prompt, the private recurrent
checkpoint covers the first 63 tokens. Writing the last prompt token
fills the second page. Publishing that page prevents the original slot
from replaying the last token, and no recurrent checkpoint at 64 exists
for another slot to attach. A longer response can trigger this problem
even when the prompt stops several tokens short of a boundary.

The decoder now keeps generated pages private to the recurrent slot.
An exact continuation still resumes the live state, and other slots
can still attach complete prompt pages with checkpoints. A regression
test restores the live 66-token continuation, the private 63-token
checkpoint and a shared 32-token checkpoint. Both replay paths match
the original logits exactly with F16 and Q8 KV.

On M2 Pro, Go 1.27.5, Step 0 Qwen3.5-9B Q4_K_M, warm up with 12 tokens,
then send lengths 28–34, 61–65, 96 and 128 twice each in succession.
For length n use token ID `1000 + (17*j+n) % 1000` at zero-based j.
Stream four greedy tokens with prompt caching enabled. Two processes
per build ran in opposite orders. Report medians for the 28 immediate
repeats. Fixed runs used 16 slots and 8,192 total context tokens.
GoAI used a shared pool with speculation and calibration off. The
macOS arm64 build of [llama-server b13382](https://github.com/ggml-org/llama.cpp/releases/tag/b13382)
(`6d44fea7e`) used 512 tokens per slot.

| Server | Repeats with reuse | First text ms | End ms |
| --- | ---: | ---: | ---: |
| Baseline F16 | 8 | 134.17 | 227.75 |
| Revised F16 | 28 | 33.87 | 127.49 |
| Baseline Q8 | 8 | 134.30 | 228.21 |
| Revised Q8 | 28 | 34.05 | 127.57 |
| llama-server F16 | 28 | 65.32 | 167.96 |

All 56 fixed F16 response texts matched across the three servers.
The revised GoAI server reused n−1 tokens on every repeat. llama-server
reported n−4. Fixed Q8 also matched all 56 baseline texts. With automatic
GoAI settings and one fresh and one cached launch per build, the same
28 repeats improved from 8 to 28 hits. Median first text fell from
134.29 to 34.07 ms and median completion from 227.78 to 128.01 ms.
All 56 automatic replies matched. The replay deliberately exercises
page boundaries and does not estimate a general hit rate.

### Dense prompt replay inside a published page (#1928)

At `858a85ac6`, a dense model rolled the matching prefix back to a
32-token boundary before writing into a shared or published page.
The decoder now copies that page into an already free page after
choosing the best idle slot. The original stays indexed. The copy
does not grow the pool or evict another page. Without spare storage
or on copy failure, the decoder still replays from the page boundary.
Tests branch on a different last token and compare against cold logits
for F16 and Q8, including a copy into another slab.

Repeat the preceding 14-length boundary replay with Qwen3-8B-Q4_K_M
on M2 Pro, Go 1.27.5. Fixed runs again use 16 slots and 8,192 total
context tokens. The macOS arm64 comparator was
[llama-server b13382](https://github.com/ggml-org/llama.cpp/releases/tag/b13382)
(`6d44fea7e`). Values are medians over 28 immediate repeats, two
processes per build in opposite orders.

| Server | Repeats with reuse | First text ms | End ms |
| --- | ---: | ---: | ---: |
| Baseline F16 | 20 | 103.86 | 192.67 |
| Revised F16 | 28 | 31.24 | 118.72 |
| Baseline Q8 | 20 | 104.09 | 193.36 |
| Revised Q8 | 28 | 31.36 | 119.14 |
| llama-server F16 | 28 | 30.40 | 117.72 |

For a repeated 64-token prompt the revised server reused 63 tokens
instead of 32. For 32 tokens it reused 31 instead of zero. All 56
responses per KV format matched their GoAI baseline. The comparator
differed from GoAI on 10 of 56 texts and returned a different text
on two repeats relative to its own cold response.

Automatic F16 selected 16 slots and 40,960 context tokens per slot
on fresh and cached launches. Its median first text fell from 104.15
to 31.46 ms and completion from 193.05 to 119.82 ms. All 56 replies
matched baseline. This workload specifically targets page boundaries.

### Replaying a dense page while the original slot is busy (#1928)

At `a1e81e975`, only an idle slot with matching token history could
supply a partial page. A peer repeating a 64-token prompt reused the
first 32 rows and recomputed 31. The decoder now uses all 32 IDs in
the final page, including the known last input, to look up an immutable
page in the adapter-specific hash chain. It copies that page into free
storage and replays the final token for fresh logits. The original slot
stays writable only beyond its published pages. Without a spare page,
a complete match or a successful copy, ordinary replay still works.
Recurrent state and complete draft hits follow their existing paths.

M2 Pro, Go 1.27.5, Step 0 Qwen3-8B-Q4_K_M. Warm up with 12 copies of
ID 111. For N = 2, 4, 8 and 16 clients and each length L = 32, 64, 96
and 128, first send the prompt once to populate the cache. Then release
N identical requests together and time until every response completes.
Use token ID `1000 + (17*j+L+N) % 1000` at zero-based j. Each request
enables prompt reuse and asks for four greedy outputs. The initial
population request is outside the timing. This measures exact repeats
on page boundaries, not general serving throughput.

Fixed runs used 16 slots and 8,192 total context tokens. GoAI disabled
calibration and speculation and used its shared pool. The macOS arm64
[llama-server b13382](https://github.com/ggml-org/llama.cpp/releases/tag/b13382)
(`6d44fea7e`) defaulted to 512 tokens per slot. Each F16 column shows
median burst time in milliseconds over four lengths and two processes.
The revised column uses the final build after extracting the hash lookup.

| Clients | GoAI before | GoAI revised | llama-server |
| ---: | ---: | ---: | ---: |
| 2 | 268.15 | 175.92 | 469.88 |
| 4 | 583.26 | 176.80 | 1,027.81 |
| 8 | 1,248.62 | 180.00 | 2,015.00 |
| 16 | 2,561.88 | 273.75 | 4,011.33 |

All 240 timed replies matched across the three builds. GoAI reused
L−1 tokens on 240 requests, up from 32. The comparator reported L−1
on 32. A single Q8 KV pass with 16 clients took 2,578.15 ms before
and 272.71 ms after at the median. All 120 Q8 replies across widths
matched baseline.

One additional run set `--kv-unified --kv-unified-per-slot 512` on
both servers with the same 8,192 total tokens. The 16-client median
was 273.95 ms for GoAI and 4,072.96 ms for llama-server. Across widths,
all 120 responses matched and the two servers respectively reused L−1
tokens on 120 and 16 requests. The comparison covers previously cached
identical prompts only.

One automatic GoAI pass per build selected 16 slots and 40,960 context
tokens per request. Median burst time with 16 clients fell from 2,568.38
to 273.81 ms. All 120 replies matched. The first request that populates
each cache and unrelated prompts do not benefit from this optimization.

### Live prompt reuse between page boundaries (#1928)

At `1f03985fc`, a second slot repeating a 47-token prompt could use
the first 32 tokens and had to prefill 14 more. A dense Metal sequence
now keeps the length and hash of its committed prompt tail. The hash
includes the adapter-specific chain of preceding pages. Another slot
can copy that page into free storage and replay just the sampling row.
The page stays private to each writer. A rewind past the saved length
invalidates the match. The full-page disk hash format is unchanged.

Repeat the preceding M2 Pro Qwen3-8B-Q4_K_M burst protocol with Go
1.27.5 and lengths 15, 46, 87 and 123, with four greedy outputs.
Prime each prompt before releasing concurrent requests. The following
medians cover all four lengths and two processes per server. The
comparator is the verified macOS arm64 release of
[llama-server b13382](https://github.com/ggml-org/llama.cpp/releases/tag/b13382)
(`6d44fea7e`). Fixed runs used 16 slots and 8,192 total context
tokens, shared for GoAI and divided across slots for llama-server.

| Clients | GoAI before ms | GoAI revised ms | llama-server ms |
| ---: | ---: | ---: | ---: |
| 2 | 254.54 | 193.94 | 467.81 |
| 4 | 476.73 | 206.30 | 977.99 |
| 8 | 836.98 | 209.39 | 1,750.71 |
| 16 | 1,616.58 | 299.72 | 3,531.61 |

All 240 revised replies matched the GoAI baseline. Every revised
request reused all but the last input token, up from 32 of 240.
The comparator reported the same reuse on 32 of 240 requests and
differed from GoAI on 16 texts. One Q8 KV pass reduced the median
16-client burst from 1,625.49 to 287.10 ms. All 120 Q8 replies matched
baseline across widths. The results describe simultaneous exact
repeats of short prompts, excluding the initial cache fill.

One automatic GoAI pass per build reduced the 16-client median from
1,622.19 to 287.72 ms. All 120 replies matched. With unified KV and
an explicit 512-token slot limit on both servers, the 16-client median
was 303.16 ms on GoAI and 3,367.06 ms on llama-server. Eight of 120
texts differed across servers in that pass.

### Sharing a cold prompt across dense Metal slots (#1928)

At `f5f04ef93`, concurrent requests could share complete KV pages,
but each could still have to process up to 31 remaining prompt rows.
For dense paged models, the scheduler now lets one request finish a
matching prefill and supplies a private copy of its last partial page
to each follower. Every request processes its own final input token.
When no free page exists or the copy fails, the scheduler counts only
the rows that the decoder actually attached. Recurrent models retain
their full-page checkpoint boundaries.

On the M2 Pro, Go 1.27.5, Step 0 Qwen3-8B-Q4_K_M, warm the server
with 12 copies of ID 111. Release N concurrent requests together for
each length L = 15, 32, 46, 87, 123 and 128, without priming the
prompt cache. Use ID `1000 + (17*j+32*L+N) % 8192` at zero-based j.
Every case has a different first token. At least one request in each
burst must report zero cached tokens. An earlier input formula reused
a prefix across cases and was discarded. Each request asks for four
greedy outputs with caching enabled. Measure from release through
the last reply.

Two opposite-order process pairs used 16 slots and 8,192 total
context tokens. GoAI used its shared pool with calibration and
speculation off. The macOS arm64 release of
[llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(`451ada150`) used 512 tokens per slot. Each median covers 12 bursts.

| Clients | GoAI before ms | GoAI revised ms | llama-server ms |
| ---: | ---: | ---: | ---: |
| 2 | 446.54 | 503.87 | 616.30 |
| 4 | 742.66 | 417.25 | 1,006.11 |
| 8 | 1,096.37 | 420.09 | 1,958.79 |
| 16 | 1,623.62 | 515.00 | 3,542.46 |

All 360 revised texts matched the GoAI baseline. The comparator
differed on 16. At 16 clients, total prefill rows across the 12
bursts fell from 3,415 to 850, counting input tokens less the sampling
row and reported reuse. Each distinct prompt needed one prefill.

One Q8 pass reduced the 16-client median from 1,313.22 to 503.50 ms.
One automatic F16 pass per build selected 16 slots and a 40,960-token
context, with 16-client medians of 2,365.20 and 517.43 ms. All 180
replies in each comparison matched. A separate 4- and 16-client pass
replaced the last input with ID 2000 plus the client index. All 120
texts matched their individual baselines. These results cover concurrent
matching prompts, not the general 64-client throughput target.

The two-client result in the main table includes one 829 ms revised
burst at 32 tokens. Four further pairs alternated process order and
repeated all six lengths using only two clients. Across these 24 bursts
per build, median time was 546.95 ms before and 414.32 ms after, with
a median paired reduction of 14.27%. All 48 replies matched. The
initial slowdown did not repeat, but latency varied across launches.

### Qwen3.5 recurrent prompt sharing on Metal (December 16, 2026)

A recurrent checkpoint must describe the exact position of its KV.
For simultaneous arrivals, the decoder copies the leader's recurrent
and convolution state together with its partial KV page. Later arrivals
can use a busy slot's saved prompt checkpoint even if that slot has
already generated more tokens. Only whole pages share storage. If a
private page is unavailable, the follower keeps its own prefix.

On M2 Pro with Go 1.27.5, compare c5b0094f9 with this change using
Qwen3.5-9B Q4_K_M (SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`) and
[llama.cpp b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
for macOS arm64. Use 16 slots, 8,192 total context, F16 KV and
prompt caching. Disable GoAI calibration and speculation. After a
12-token warmup, synchronize concurrent HTTP completions for each
length L in 15, 33, 46, 87 and 128. Input ID j (zero-based) is
`1000 + (17*j + 32*L + clients) % 8192`. Generate four greedy tokens.
Primed runs send one identical request before timing each burst.

Median wall time from releasing the clients until the last reply,
in milliseconds, over two passes per GoAI build and one for llama.cpp.

| Primed | Clients | GoAI before | GoAI revised | llama-server |
| --- | ---: | ---: | ---: | ---: |
| No | 4 | 618.54 | 388.51 | 969.09 |
| No | 16 | 1,381.67 | 514.29 | 3,046.02 |
| Yes | 4 | 516.68 | 205.40 | 931.88 |
| Yes | 16 | 1,211.53 | 348.68 | 3,156.51 |

All 400 revised and 200 comparator texts matched the corresponding
baseline. At 16 clients, total unprimed prefill rows fell from 3,232
to 608, excluding the final sampling row. Every primed request reused
L−1 tokens. With unified KV and 512 tokens per slot on both servers,
one further unprimed pass measured 513.51 ms for GoAI and 3,040.71 ms
for llama-server at 16 clients. Both matched all 100 baseline replies.

A separate Q8 pass cut the unprimed 16-client median from 1,387.80
to 516.78 ms. Changing the final input ID to 2000 plus each client's
index with F16 KV gave 1,379.65 and 517.69 ms. In each pass all 100
revised replies matched their individual baselines.

On the 64-client short trace (seed 1867, 32 arrivals/s, 128 input and
256 output tokens, automatic parallelism, 22,528 total context, 9,216
per slot, microbatch 256), the parent delivered 189.30 and 189.28
output tokens/s. This build delivered 189.23 with median per-stream
ITL of 77.12 ms. All three runs reused 6,079 tokens and agreed on all
64 response hashes. Each matched 59 of 64 from the older #2193 run.
This is 87.72% of the historical 215.72 tokens/s tuned reference.
The 95% concurrency target remains open.

### Paired input tiles for mapped Q4_K and Q6_K (#1928)

For 9–16 token rows, the Metal packer now places two adjacent input
tiles in one 16-byte vector per lane. The projection loads that vector
once and consumes its halves in the original order. Scratch size and
float32 accumulation order stay unchanged.

Compare `edbc8f469` and this change on the M2 Pro with Go 1.27.5 and
the Qwen3.5-9B Q4_K_M checkpoint above. Each run used 24 slots, 512
tokens per slot and 8,192 shared KV tokens. After distinct 32-token
prompts per stream and eight warmup steps, time 32 greedy decode
steps. Each sweep (16/17/24 and 9/12/16) ran twice in opposite process
orders. The table shows mean aggregate output tokens/s. All 12 paired
hashes of generated IDs and final float32 logits matched.

| Streams | Before | Revised |
| ---: | ---: | ---: |
| 9 | 124.70 | 126.72 |
| 12 | 162.38 | 164.90 |
| 16 | 209.36 | 211.92 |
| 17 | 170.75 | 170.45 |
| 24 | 227.28 | 228.83 |

All four 16-stream pairs improved, by 0.59–2.01%. At 17 and 24
streams the projection uses its original three-tile layout.

Repeating the 64-client short trace above with Transformers 5.27.1,
both fresh launches selected 16 slots and 31 mixed prompt rows.
The revised build ran first. Output rose from 189.21 to 191.58
tokens/s and median per-stream ITL fell from 77.14 to 76.08 ms.
Both runs reused 6,079 prompt tokens and all 64 response hashes
matched. This single pair reached 88.81% of the historical fixed-64
reference, still below the 95% target.

### Four input tiles per load at small batch sizes (#1928)

At `56a663581`, mapped Q4_K and Q6_K projections with one eight-row
token tile loaded each pair of half values separately. The Metal packer
now places four successive input tiles in one 16-byte vector per lane.
The same indexing covers both one and two token tiles. The shader keeps
the accumulation order and the packed buffer size. The byte-pair test
checks seven and eight rows against the CPU reference independently
of the 16-row projection.

On M2 Pro with Go 1.27.5 and Qwen3.5-9B Q4_K_M, repeat the preceding
decode protocol with 3, 4, 8, 12 and 16 streams. Two process pairs
ran in opposite orders. All ten paired hashes of generated IDs and
final float32 logits matched. Mean aggregate output tokens/s follow.

| Streams | Before | Revised |
| ---: | ---: | ---: |
| 3 | 62.55 | 66.03 |
| 4 | 81.75 | 86.69 |
| 8 | 155.28 | 164.99 |
| 12 | 164.73 | 164.59 |
| 16 | 212.25 | 212.33 |

The short serving trace used 64 requests capped at eight concurrent
clients, seed 1867, 32 arrivals/s and Transformers 5.27.1. All three
servers completed every request with 128 input and 256 output tokens.
Use 22,528 total context, 9,216 tokens per slot and a 2 GiB fit target.
Both GoAI builds used 256-row microbatches and chose 16 slots and 31
mixed prompt rows. [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(macOS arm64, `451ada150`) used 16 slots, unified KV and flash attention.

| Server in run order | Output tokens/s | Median per-stream ITL (ms) | Median cached tokens |
| --- | ---: | ---: | ---: |
| GoAI before | 144.93 | 51.35 | 96 |
| GoAI revised | 152.07 | 48.83 | 96 |
| llama-server | 93.14 | 71.49 | 0 |

All 64 GoAI response hashes matched between builds. Both reused
6,079 prompt tokens. Only 12 of 64 llama-server texts matched GoAI.
The single serving pass includes differences in prompt reuse and
generated text. It measures throughput on this trace and establishes
neither output quality nor the best hand-tuned configuration.

### Compact Q5_K activation loads on M2 Pro (#1928)

Compared with `b72d3b1c3`, the half-input Q5_K projection now reads
four activation tiles at a time for 3–16 rows when both matrix
dimensions reach 4,096. A single token tile shares a vector across
four input tiles. Two token tiles share one across two input tiles.
Three token tiles retain the padded layout. Full-precision projections
and smaller matrices keep their existing layouts.

An exploratory version also changed smaller matrices. At 2,048 × 2,048
and 16 rows it took 55.86 µs versus 53.42 µs for the parent, so we
kept the compact path on the existing single-SIMD-group grid. With
the original layout the same case measured 53.47 versus 53.03 µs.
Small-grid timing varied, including 45.53 versus 44.06 µs at eight rows.

Go 1.27.5 ran three process pairs, reversing order for the middle
pair. Rotate 16 resident matrices for the square shape and eight for
the larger shape. Each cell is the median across processes of nine
timed passes after warmup, in GPU microseconds per projection.

| Outputs × inputs | Rows | Before | Revised |
| --- | ---: | ---: | ---: |
| 4,096 × 4,096 | 8 | 108.96 | 104.77 |
| 4,096 × 4,096 | 16 | 155.52 | 152.57 |
| 8,192 × 4,096 | 8 | 187.73 | 183.00 |
| 8,192 × 4,096 | 16 | 284.12 | 278.78 |

All 285 paired output hashes matched across 32 shape/width cases and
a separate 2–64 row sweep per pair. The CPU reference test checks
the fifth bit with exactly representable scales and integer weights.

Using the same 24-slot paged Qwen3.5-9B Q4_K_M decode setup as above,
all 15 paired token and final logit hashes matched. Median aggregate
decode across three pairs rose from 164.15 to 165.29 tokens/s at
eight streams and from 211.94 to 213.02 at 16. The individual
16-stream gains ranged from 0.30% to 0.53%.

One short HTTP replay per configuration used Transformers 5.27.1,
64 clients, 32 arrivals/s, seed 1867, 22,528 shared context tokens,
9,216 tokens per slot, microbatch 256 and a 2 GiB fit target. All
requests returned 256 output tokens for 128 input tokens. Each run
reused 6,079 prompt tokens.

| Build and slots | Output tokens/s | Median per-stream ITL (ms) |
| --- | ---: | ---: |
| Parent, automatic (16) | 191.69 | 76.09 |
| Revised, automatic (16) | 192.19 | 75.83 |
| Revised, fixed 64 | 216.73 | 264.67 |

All 64 automatic response hashes matched between builds. Fixed 64
matched 61 of 64. Automatic throughput reached 88.68% of fixed 64,
below the 95% target. Fixed 64 exceeded the balanced 100 ms ITL
limit. A single replay cannot establish a sustained serving gain.

### Extending a busy slot's recurrent checkpoint (#1928)

At `bcf7ca9e6`, a busy Qwen3.5 slot could lend its saved checkpoint
only if the new prefill ended exactly there. A longer request often
replayed the last partial page. The decoder now compares the entire
saved prompt against the start of the new one and chooses the longest
matching checkpoint in the same adapter mix. It copies the partial
page only when this improves on the idle slot and shared page index.
The new request may end on any page boundary.

On M2 Pro with Go 1.27.5, use Qwen3.5-9B Q4_K_M, 16 slots and 8,192
total context tokens with prompt caching. Turn off GoAI calibration
and speculation. After a 12-token warmup, prime a prompt of length L
in 15, 46, 63, 87 and 128 using IDs `1000 + (17*j + 32*L + clients) % 8192`
for zero-based position j. Each follow-up keeps the first L−1 tokens,
adds ID 2000 plus its client index and then repeats ID 3000 plus that
index N times. Generate four greedy tokens. This extends prefill by N
rows because the final input is used for sampling. Set N to 12 or the
distance to the next 32-row boundary.

Median wall time in ms from releasing the clients together through the
last HTTP reply. Each GoAI build ran two passes in opposite orders.
[llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(macOS arm64, `451ada150`) ran one pass.

| Extension | Clients | GoAI before | GoAI revised | llama-server |
| --- | ---: | ---: | ---: | ---: |
| To boundary | 4 | 776.56 | 357.75 | 1,128.81 |
| To boundary | 16 | 2,365.73 | 897.93 | 4,781.73 |
| 12 rows | 4 | 824.30 | 366.49 | 1,210.48 |
| 12 rows | 16 | 2,653.13 | 994.60 | 4,387.13 |

All 400 revised and 200 comparator texts matched the corresponding
parent replies. All revised requests reused L−1 rows. For 16 clients
and 12 additional rows, total prefill across ten bursts fell from
5,668 to 1,920 rows, excluding the sampling row.

One Q8 pass with 12 additional rows reduced the 16-client median from
2,651.37 to 992.40 ms. All 100 revised replies matched. The preceding
64-client short trace with Transformers 5.27.1 produced 192.10 tokens/s
and 75.89 ms median per-stream ITL, versus 192.19 and 75.83 on the
parent. All 64 responses matched and both runs reused 6,079 tokens.
The short prompts share 104 tokens but diverge before the 127-row
prompt checkpoint. This change requires an entire saved prefix match.

### Sharing prompt branches inside a page on Metal (#1928)

At `07b4b8ebf`, equal-length requests that diverged during prefill
shared only complete 32-token pages. With a full page in common,
the scheduler now extends the shared part through a further eight
or more matching tokens. A complete prompt match can still reuse a
shorter tail. Each follower writes its own final page.

A recurrent model needs its exact state at each split. The decoder
keeps a copy of that partial page in the existing eviction queue and
charges the snapshot to the existing checkpoint budget. A bit mask
on the preceding page records the possible lengths. A hit requires
the complete adapter-specific prefix hash and a live snapshot.
Evicting either leaves the next shorter match available.

**Correctness during scratch growth.** A 40-row prefill followed by
four 23-row appends exposed nonfinite values on the M2 Pro. Allocating
a snapshot without copying state was sufficient to reproduce it. The
first layer's normalized inputs stayed finite, but its QKV and gate
projections contained NaNs. A blit writing the new half-output buffer
before its first use fixed the reproduction. An empty blit did not.
Both zero and nonzero fills worked, so the low-level cause remains
unconfirmed. The M2 Pro path now fills each new expansion output once.

The 9B reproducer failed with the original Metal bridge. With the
write, all 20 full-logit hashes in four fresh processes matched the
finite reference for the corresponding shape. On Qwen3.5-2B and 9B
Q4_K_M, `TestQwen35BranchPrefillGrowth` also verified finite logits
and exact full-vocabulary equality after releasing the four original
slots and restoring from the saved checkpoint.

**Serving.** Go 1.27.5 and Transformers 5.27.1 used the preceding
64-client Qwen3.5-9B short trace on M2 Pro, with 128 input and 256
output tokens per request. Counts include the four-output warmup.
Both automatic builds selected 16 slots. The table shows two-run
means for automatic mode and one fixed-width run.

| Build and slots | Prefill rows | Reused rows | Output tokens/s | Median per-stream ITL (ms) |
| --- | ---: | ---: | ---: | ---: |
| Parent, automatic | 2,176 | 6,079 | 192.08 | 75.92 |
| Revised, automatic | 1,488 | 6,767 | 197.95 | 75.97 |
| Revised, fixed 64 | 1,444 | 6,811 | 218.54 | 264.76 |

Automatic throughput reached 90.58% of fixed 64, below the 95%
target. Both automatic builds repeated their own 64 text hashes.
Across builds 54 matched. The changed prefill grouping affects the
numerical comparison. The full-logit check above uses identical
grouping and does not establish text parity across groupings.

A prototype without a reusable branch snapshot fell to 187.40
tokens/s. Recording only one branch length per page gave 193.44
and 193.24 tokens/s in two implementations. The final index keeps
all measured lengths within each page.

**Cold divergent prompts.** Use the preceding extended-prompt harness
without priming, with L in 41, 49, 63, 105 and 127 and N fixed at 23.
Each request branches immediately after the common L−1 tokens and
generates four greedy tokens. Median time through the last HTTP reply
covers three passes per GoAI build and one for [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(macOS arm64, `451ada150`).

| Clients | Parent (ms) | Revised (ms) | llama-server (ms) |
| ---: | ---: | ---: | ---: |
| 4 | 986.08 | 983.76 | 1,484.35 |
| 16 | 3,030.25 | 2,156.85 | 5,141.90 |

Before the Metal fix, 15 of 300 prototype requests returned four
exclamation marks. All 300 final texts and all 100 comparator texts
matched the parent. Four-client times were effectively unchanged.

### Removing the padding tile at 17–24 streams (#1928)

Compared with `b79a8a722`, the compact Metal packer now places four
consecutive input tiles in each 16-byte vector for one, two or three
eight-row token tiles. A lane loads one vector per token tile and
consumes its components in input order. The three-tile path reads
three vectors per band instead of four and requests 48 bytes of
activation scratch per input channel instead of 64. Wider batches
retain their original layout. CPU reference tests select distinct
blocks for the first and third tiles, including partial final tiles.

Go 1.27.5 on M2 Pro used Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 24 slots, 512 context tokens per slot and 8,192 shared KV tokens.
Each stream starts from a distinct 32-token prompt. After eight warmup
steps, time 32 greedy steps. The table shows median aggregate tokens/s
over three process pairs, reversing order in the middle pair. All nine
paired hashes of generated IDs and final float32 logits matched.

| Active streams | Before | Revised |
| ---: | ---: | ---: |
| 16 | 213.11 | 220.45 |
| 17 | 170.58 | 179.59 |
| 24 | 228.69 | 240.44 |

For a separate 4,096 × 4,096 projection sweep, all 317 outputs were
finite and matched their parent hashes. That covers 2–128 rows for
Q4_K and Q6_K and 2–64 rows for Q5_K.

The 64-client short trace used Transformers 5.27.1, seed 1867, 32
arrivals/s, 22,528 total context, 9,216 tokens per slot and a 2 GiB
fit target. Every run completed all 64 requests with 128 input and
256 output tokens each. GoAI used a 256-row microbatch. Both automatic
builds selected 16 slots and reused 6,767 prompt tokens. Fresh
calibration measured 102.33 ms before and 97.39 ms after at 17 streams.
That extra stream still reduced aggregate throughput relative to 16.

| Server in run order | Output tokens/s | Median per-stream ITL (ms) | Text matches vs parent |
| --- | ---: | ---: | ---: |
| Revised auto, fresh | 204.22 | 73.39 | 64 |
| Parent auto, fresh | 198.26 | 75.85 | 64 |
| Revised fixed 22 | 200.22 | 99.63 | 55 |
| Revised fixed 24 | 214.84 | 101.05 | 56 |
| Revised fixed 64 | 218.55 | 264.61 | 55 |
| Revised auto, cached | 204.36 | 73.32 | 64 |
| llama-server b13385 | 102.48 | 126.44 | 12 |

Mean automatic throughput was 93.47% of the fastest fixed width
tested here. The 95% target remains open. Fixed 24 and 64 exceeded
the balanced 100 ms limit. [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(macOS arm64, `451ada150`) used 16 slots, unified KV and flash
attention. Median cached tokens were zero for llama-server and 108 for
automatic GoAI. The serving comparison includes differences in prompt
reuse and generated text.

### Addressing three-tile quantized inputs on M2 Pro (#1928)

Compared with `7adde294f`, mapped Q4_K and Q6_K projections and half-input
Q5_K projections at 17–24 rows now advance each lane's input pointer
by one 256-channel block. The eight bands use
fixed offsets within the block. Each band consumes one vector per lane
per token tile. The last iteration leaves the pointer inside the buffer.

A 16-stream Qwen3.5-9B Q4_K_M profile attributed 36.06 ms of one step
to 131 Q4_K projections, 14.68 ms to 22 Q6_K projections and 10.27 ms
to 48 Q5_K projections. The uninstrumented comparison below follows
the preceding Go 1.27.5 decode protocol with three alternating pairs.
All nine paired hashes of generated IDs and final logits matched.

| Active streams | Parent tokens/s | Revised tokens/s | Median paired change |
| ---: | ---: | ---: | ---: |
| 16 | 220.44 | 220.37 | +0.08% |
| 17 | 179.66 | 181.79 | +1.24% |
| 24 | 240.14 | 242.80 | +1.11% |

The 16-stream path is unchanged. Earlier trials that shared one
activation load across two output fragments slowed the 16-row Q4_K
projection by 5–29%. Reusing Q6_K high bits for two tiles and changing
the unpack arithmetic gave mixed results across matrix shapes. Those
variants were dropped.

The same 64-client short trace used Transformers 5.27.1 and 24 fixed
slots, 22,528 total context tokens and 9,216 per slot. Each request
consumed 128 input and 256 output tokens. GoAI used a 256-row
microbatch and a 2 GiB fit target. The parent and fresh revised
runs reused 6,750 prompt tokens. The cached launch reused 6,794.
A Q4_K-only prototype recorded median per-stream ITLs of 100.26
and 100.33 ms. The final change covers all three formats.

| 24 slots | Output tokens/s | Median per-stream ITL (ms) | Matches vs parent |
| --- | ---: | ---: | ---: |
| Parent, fresh | 214.35 | 101.18 | 64/64 |
| Revised, fresh | 216.57 | 99.998 | 63/64 |
| Revised, cached | 216.69 | 99.930 | 58/64 |
| llama-server b13385 | 104.79 | 182.97 | 10/64 |

[llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
(macOS arm64, `451ada150`) used unified KV and flash attention.
Its median cached prompt length was zero versus 108 for GoAI.
The comparison includes different cache reuse and generated text.
The revised 24-slot runs were within 0.07 ms of the balanced 100 ms limit.
This leaves little margin for noise. Their texts matched each other
on 57 of 64 requests. The serving runs had different scheduling and
prompt reuse, so they cannot establish numerical parity on their own.

The separate 4,096-square sweep matched all 317 parent hashes at
2–128 rows for Q4_K and Q6_K and 2–64 rows for Q5_K. Automatic
admission selected 16 slots and delivered 204.25 tokens/s at 73.39 ms
median ITL, versus 204.19 tokens/s at 73.46 ms on the instrumented
parent. Of the 64 automatic replies, 63 matched. These results leave
the automatic throughput target open.

### Configurable recurrent checkpoint spacing (#1877)

On `1c66f85fa`, llama.go accepted `-cms 128` and printed a warning
that it had no effect. The scheduler now uses the requested interval
for periodic Metal recurrent checkpoints. The CLI accepts the long
form `--checkpoint-min-step` and `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT`.
The flag takes precedence over the environment. The default remains
512 tokens. Zero permits each 32-token page. Shared branches and the
last complete page can be saved separately.

Go 1.27.5 on M2 Pro served Qwen3.5-9B Q4_K_M with two slots and 2,048
total context tokens, with GoAI calibration and speculation off.
After a 12-token warmup, send a prefix of length L with IDs
`1000 + (17*j + 32*L) % 8192` at zero-based index j. Append ID
2000+i and 32 copies of 3000+i for i from 0 to 4. Generate four
greedy tokens on each request. Exclude the first request per length
from the medians. GoAI also sends a cold control with i=10.

Median follow-up HTTP time in milliseconds with `-cms 128`, eight
samples per GoAI cell and four per [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
cell (macOS arm64, `451ada150`).

| Shared tokens | GoAI parent | GoAI revised | llama-server | Revised tokens reused |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 489.76 | 490.18 | 504.57 | 0 |
| 128 | 678.29 | 229.83 | 700.28 | 128 |
| 160 | 756.92 | 326.80 | 800.15 | 128 |
| 256 | 1,296.29 | 232.17 | 1,111.28 | 256 |

Both the parent and llama-server reported zero cached tokens in these
cases. The unchanged GoAI default also reported zero. A 65-token
minimum rounded to 96 and reused 0, 96, 96 and 192 tokens respectively.
With zero, all four lengths were fully reusable. Cold controls always
reported zero. All 120 revised responses across the default and three
explicit intervals and all 20 comparator responses matched the parent.
These synthetic short requests test prefix reuse, not general throughput.

On a synthetic Metal fixture, changing prefill batch widths changed
logits by up to 2.87 × 10⁻⁶ without changing the predicted token.
With identical batch widths the restored and cold logits matched
exactly for contiguous and paged caches.

### Bounding recurrent prompt checkpoints per slot (#1877)

On `1d086d4e2` the server accepted `-ctxcp 0` but still saved recurrent
snapshots. The new implementation charges each shared snapshot to its
creating slot and reuses an existing buffer at the slot limit. The
decoder's independent 256 MiB budget still applies. The scheduler skips
periodic stops that would be displaced by later snapshots during the
same prefill. Disabling prompt checkpoints preserves live prefix forks
and context-shift state.

Go 1.27.5 on M2 Pro served the preceding Qwen3.5-9B Q4_K_M checkpoint
with two slots, 2,048 context tokens, `-cms 64`, calibration off and
speculation off. Repeat the preceding prefix experiment at lengths
128, 256 and 384 with 96 copies of the final ID instead of 32. Send
three cached requests per length followed by one uncached control.
Each cell below shows the mean of the two follow-ups after priming.
The RSS column is a single process sample from `ps` after the final
control. It excludes some device allocations and is not peak memory.

| Checkpoint limit | 128 (ms) | 256 (ms) | 384 (ms) | Final RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Parent, zero ignored | 429.97 | 430.12 | 431.36 | 776.4 |
| Zero | 869.77 | 1,492.93 | 1,882.88 | 529.7 |
| One | 870.06 | 1,496.03 | 1,873.87 | 621.9 |
| Two | 860.70 | 1,353.45 | 1,710.34 | 737.5 |
| Three | 430.45 | 429.95 | 431.82 | 784.5 |
| Default (32) | 426.33 | 429.53 | 431.36 | 774.7 |

Three snapshots retained the common prefix, the next 64-token
boundary and the final prompt state. Smaller limits missed the common
prefix in this workload. All 60 revised texts matched the parent.
[llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
with the same slot count, context, spacing and limit of three reported
zero prompt reuse and mean follow-up times of 898.45, 1,305.46 and
1,705.82 ms. All nine comparator texts matched. Checkpoint placement
differs between the servers, so the results depend on the prompt shape.

### Idle Metal prompt cache budget (#1877)

On `4947ef2b3`, llama.go accepted `-cram 0` and still restored every
tested prefix. The new implementation charges idle KV and saved
recurrent states when a slot finishes. A shared physical page counts
once. Live pages stay available until the last active user finishes.
Eviction returns pages to the pool and releases saved snapshots.
Contiguous decoders discard complete idle prefixes. The budget does
not include unused slab capacity, weights or active inference memory.

Go 1.27.5 on M2 Pro served the preceding Qwen3.5-9B Q4_K_M workload
with two slots, 2,048 context tokens, `-cms 64` and calibration and
speculation off. Use shared lengths of 64, 128 and 256 with 32 copies
of the final ID. Each length has one priming request, two distinct
follow-ups and a cold control. The table shows the last length only.
Time is the mean of the two follow-ups. RSS is one process sample from
`ps` after the cold control, excluding some device allocations.

| Budget (MiB) | Reused tokens | Follow-up (ms) | Final RSS (MiB) |
| --- | ---: | ---: | ---: |
| Parent, zero ignored | 256 | 229.84 | 698.7 |
| 0 | 0 | 1,293.63 | 450.9 |
| 64 | 64 | 841.42 | 508.4 |
| 128 | 128 | 637.39 | 557.8 |
| 256 | 256 | 236.48 | 653.6 |
| Default (8,192) | 256 | 233.56 | 704.2 |

All 60 revised texts matched the parent. Cold controls reused zero
tokens. With a 128 MiB limit, [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
reported zero reused tokens at all three lengths and averaged 1,110.56 ms
for the last pair. Its nine texts matched the parent. The two servers
differ in cache placement, so these numbers apply to this prompt sequence.

### Distributing recurrent snapshots within the byte budget (#1928)

On the M2 Pro, the Qwen3.5-9B Q4_K_M checkpoint needs about 50 MiB
per saved state. Only five fit in 256 MiB. On `92b0dc0a3`, an initial
4,096-row prefill with default spacing saved eight states and evicted
the first three. The new scheduler retains the final state, reserves
the last complete page when necessary and distributes the remaining
snapshots across eligible periodic stops. Tighter per-slot caps still
choose the most recent stops. Other slots and context shifts can
evict snapshots earlier.

Use Go 1.27.5, two slots, 12,288 total context tokens and four greedy
outputs with EOS ignored. Disable GoAI calibration and speculation.
After a 12-token warmup, for each i from 2 through 7, prime 4,096 IDs
`1000 + (17*j + 301*i) % 8192` followed by ID 3000. Send a follow-up
with the first 512*i IDs, 32 copies of 2000+i and ID 3000. Time each
HTTP request separately. The table shows one pass, in milliseconds,
with [llama-server b13385](https://github.com/ggml-org/llama.cpp/releases/tag/b13385)
for macOS arm64 (`451ada150`) at its default checkpoint spacing.

| Shared rows | Parent reused | Revised reused | Parent ms | Revised ms | llama-server ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0 | 1,024 | 3,207 | 251 | 3,592 |
| 1,536 | 0 | 1,024 | 4,711 | 1,740 | 5,248 |
| 2,048 | 2,048 | 2,048 | 241 | 241 | 6,924 |
| 2,560 | 2,560 | 2,048 | 245 | 1,777 | 8,572 |
| 3,072 | 3,072 | 3,072 | 252 | 246 | 10,260 |
| 3,584 | 3,584 | 3,584 | 249 | 249 | 317 |

Total follow-up time fell from 8.90 to 4.50 s. The 2,560-row case
lost its exact hit and replayed 512 extra tokens. Median prime time
was 12.37 s before and 12.35 s after. llama-server reused only the
last prefix (3,581 tokens) and took 34.91 s for the six follow-ups.
All 12 revised texts and all 12 comparator texts matched the parent.

An initial implementation merged prefill chunks between surviving
checkpoints. With 512 initial rows and `-cms 64` it raised median cold
time from 1.70 to 1.85 s. The final implementation keeps the original
projection widths and skips only snapshot copies. Repeating the six
pairs at this smaller scale with 64*i shared rows gave 1.70–1.71 s
median prime times on both builds and reduced total follow-up time
from about 2.37 to 1.79 s in each pass.

For the mixed serving trace, Transformers 5.27.1 generated 62 requests
of 128 input and 256 output tokens and two of 8,192 input and 32 output
tokens. Use 16 clients, seed 1867, 32 arrivals/s, 65,536 shared context
tokens, 9,216 per slot, microbatch 256 and a 2 GiB fit target. Both
automatic runs selected 16 slots. All runs completed all 64 requests.

| Run | Output tokens/s | Median per-stream ITL (ms) | Reused tokens | Matches vs parent |
| --- | ---: | ---: | ---: | ---: |
| Parent auto | 140.22 | 73.48 | 14,331 | 64/64 |
| Revised auto | 142.82 | 73.43 | 14,828 | 59/64 |
| Revised fixed 16 | 141.42 | 73.34 | 14,547 | 62/64 |

Both long responses matched across automatic runs. The five differences
were short responses. Prompt reuse varied between runs. One pass per
setting does not establish a sustained throughput gain or the best
fixed width.

### Extra recurrent checkpoints in unused Metal slots (#1928)

Compared with `fc33e28ce`, a paged Qwen decoder can keep a skipped
checkpoint in the recurrent state and convolution windows of an
otherwise empty slot. The slot stays available for admission. It holds
a prefix digest and no KV page references. Reuse requires the matching
adapter and the complete page chain. The idle cache budget accounts
for the state even though no separate snapshot buffer was allocated.

On M2 Pro with Go 1.27.5 and Qwen3.5-9B Q4_K_M, repeat the preceding
six-pair protocol with four slots and 12,288 total context tokens. Use
a 12-token warmup, disable GoAI calibration and speculation, and request
four greedy tokens with EOS ignored. With the default 512-token checkpoint
spacing, each initial request has 4,096 prefill rows and one sampling
row. [llama-server b13391](https://github.com/ggml-org/llama.cpp/releases/tag/b13391)
(macOS arm64, `0b06dcc03`) used unified KV and 12,288 tokens per slot
to accommodate the initial prompts.

| Shared rows | Parent reused | Revised reused | Parent ms | Revised ms | llama-server ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1,024 | 237 | 235 | 3,599 |
| 1,536 | 1,024 | 1,536 | 1,740 | 237 | 5,254 |
| 2,048 | 2,048 | 2,048 | 246 | 241 | 6,919 |
| 2,560 | 2,048 | 2,560 | 1,776 | 242 | 8,581 |
| 3,072 | 3,072 | 3,072 | 244 | 246 | 10,266 |
| 3,584 | 3,584 | 3,584 | 249 | 249 | 326 |

Total follow-up time in this pass fell from 4.49 to 1.45 seconds.
Median initial latency was 12.35 seconds in both builds. llama-server
reused 3,581 tokens in the last case and zero elsewhere. All 12 revised
and 12 comparator texts matched the parent. At 512 prefill rows and
64-token spacing, follow-up time fell from 1.81 to 1.39 seconds.
All 12 GoAI texts matched at this smaller scale as well.

With two slots and the same warmup, there was no unused slot for
either of two 2,560-token follow-ups. Both builds restored 2,048
tokens and took about 1.78 seconds per follow-up. All four texts
matched. This extra coverage depends on spare slot state and does
not resolve the two-slot tradeoff in the preceding experiment.

### Repeated branches from an idle checkpoint (#1928)

On the same M2 Pro and four-slot Qwen3.5-9B setup, compare against
`39806bade`. Use the default checkpoint spacing. After the warmup,
run m = 5 then 3 in one process. Prime each case with 4,096 token IDs
`1000 + (17*j + 301*m) % 8192` starting at j = 0, followed by ID 3000.
Send five serial requests sharing the first 512*m IDs, then 32 copies
of ID 2000+m+i for i = 0 through 4, then ID 3000. Report the sum of
the five HTTP latencies excluding the primer. GoAI results average
two fresh processes. llama-server b13392 ran once with unified KV.

| Shared tokens | Parent (s) | Revised (s) | llama-server (s) |
| ---: | ---: | ---: | ---: |
| 2,560 | 2.746 | 1.227 | 16.021 |
| 1,536 | 2.693 | 2.689 | 12.596 |

The parent fell back to 2,048 tokens on the second 2,560-token request.
Copying the recurrent state to an older idle slot preserved all five
hits in both runs. The copy can displace an older prefix. With only one
slot available or a failed copy, the request resumes in place. Admission
counts shared pages already held by active requests when the parked
state matches and no private history can supersede it.

Both builds still reused only 1,024 tokens on the first 1,536-token
request after the earlier branches had filled the slots. All 24 revised
and 12 llama-server responses matched the parent. This trace measures
serial prefix reuse with calibration disabled. It cannot establish the
optimal stream count for concurrent clients.

### Reclaiming a slot from an older branch (#1928)

Repeat the preceding M2 Pro Qwen3.5-9B protocol against `acc1167e3`
with Go 1.27.5. After the first five requests, two idle continuations
shared their first 2,560 tokens. The parent overwrote the only parked
state three times during the second primer. An older branch can now
yield its slot if it has no private snapshot and shares a physical KV
page with the newest idle continuation at most two pages from its end.
This keeps the newest continuation but may require replay if the older
branch returns. No additional snapshot buffer is allocated.

| Shared tokens | First follow-up before / after (ms) | All five before / after (ms) |
| ---: | ---: | ---: |
| 2,560 | 244 / 245 | 1,220 / 1,215 |
| 1,536 | 1,741 / 240 | 2,687 / 1,191 |

Means cover two fresh processes per build. All 24 revised responses
matched. All ten 1,536-token follow-ups reused their full prefix.
With 64-token spacing and 512 prefill rows, five 192-token branches
took 1,349 / 1,158 ms in one pass. All 12 responses matched.

For a separate eviction check, use four slots, 64-token spacing, one
greedy output and no warmup. Send three distinct 257-token prompts,
then an unrelated 513-token prompt. Append two IDs to the oldest or
newest short prompt, using a fresh process for each case. Evicting
by age alone dropped the oldest hit from 257 tokens to zero and
increased latency from 62 to 863 ms. Requiring shared pages preserved
both 257-token hits at about 62 ms. All ten responses matched the parent.

### Parallel greedy token selection on Apple Silicon (#1928)

Compared with `02f01f1bb`, the Metal bridge scans independent rows of
shared logits on up to eight dispatch workers when at least two rows
contain at least 262,144 scores in total. After the NEON maximum reduction,
the search checks 16 scores per iteration and resolves ties in the
first matching block. The dispatch completes before Go reads the results.

On M2 Pro with Go 1.27.5, run `BenchmarkMetalResidentArgmaxRows` in
three process pairs, reversing order in the middle pair. Median times
in microseconds per batch at 248,320 scores per row follow. Both
versions reported zero Go allocations per call.

| Rows | Parent µs | Revised µs |
| ---: | ---: | ---: |
| 1 | 35.66 | 30.12 |
| 2 | 66.79 | 37.52 |
| 4 | 133.02 | 46.40 |
| 8 | 274.68 | 69.24 |
| 16 | 602.56 | 114.59 |
| 64 | 2,065.74 | 571.73 |

Repeat the 64-client short trace from the 17–24 stream experiment
with the same Qwen3.5-9B Q4_K_M, Transformers 5.27.1, seed 1867,
32 arrivals/s, 22,528 shared context tokens, 9,216 per slot and a
256-row GoAI microbatch. All requests consumed 128 tokens and emitted
256. Both automatic plans selected 16 slots. Text matches compare
each run to the parent at the same width, with the fresh automatic
run as the reference for llama-server.

| Server in run order | Output tokens/s | Median per-stream ITL (ms) | Matches |
| --- | ---: | ---: | ---: |
| Parent auto, fresh | 203.58 | 73.43 | 64 |
| Parent fixed 64 | 219.10 | 264.78 | 64 |
| Parent auto, cached | 204.26 | 73.43 | 64 |
| llama-server b13393 | 102.12 | 126.68 | 12 |
| Revised auto, fresh | 204.28 | 73.34 | 64 |
| Revised fixed 64 | 220.00 | 263.81 | 64 |
| Revised auto, cached | 204.60 | 73.26 | 64 |

Mean automatic throughput rose from 203.92 to 204.44 tokens/s in
these two passes. The revised mean reached 92.93% of fixed 64, below
the 95% target. Fixed 64 exceeded the balanced 100 ms limit. The
[llama-server b13393](https://github.com/ggml-org/llama.cpp/releases/tag/b13393)
arm64 build (`e3ddd015d`) used 16 slots, unified KV and flash attention.
Its median cached prompt length was zero versus 108 tokens for GoAI.
The HTTP measurements include differences in caching and output text.
An earlier parallel-only trial differed on one automatic response.
The final fresh and cached runs both matched all 64 parent responses.

For a fixed-batch check on Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`),
use 64 slots, 512 context tokens per slot and 8,192 shared KV tokens.
Start each stream with a distinct 32-token prompt. Hash all 40 greedy
steps and the final float32 logits.
Hashes matched at 1, 2, 4, 8, 16, 17, 24 and 64 active streams.
A separate diagnostic replay checked every row against the parent
selector on the same logits. All 16,388 choices including warmup
matched, with 16,377 on the parallel path.

### Reusing Q6_K high bits at 9–16 streams (#1928)

Compared with `bad0f02fd`, mapped two-tile projections load the high
bits once for each four-band group. Each unpacked byte holds a level
from 0 to 63. Subtracting 32 in signed bytes before conversion to float
preserves the full range. Applying the same subtraction to every width
slowed the eight-stream output head, so the change is limited to the
two-tile path. Unpacking Q4_K scales in groups also regressed several
shapes and was discarded.

On M2 Pro with Go 1.27.5, time seven Metal passes after warmup and
take the median per resident matrix. At 16 streams the median across
five parent and three revised processes fell from 436.30 to 422.23 µs
for a Q6_K down projection with 12,288 inputs and 4,096 outputs. For
the 4,096-input, 248,320-output head it fell from 7,490 to 7,463 µs.
A separate 4,096-square sweep matched all 317 parent output hashes
for Q4_K and Q6_K at 2–128 rows and Q5_K at 2–64 rows.

Use Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`),
24 slots, 512 context tokens per slot and 8,192 shared KV tokens.
After distinct 32-token prompts and eight warmup steps, time 32 greedy
steps. Median aggregate output tokens/s across three process pairs
follow, reversing order in the middle pair. All 15 pairs matched on
generated IDs and final float32 logits.

| Active streams | Parent | Revised |
| ---: | ---: | ---: |
| 8 | 165.31 | 165.13 |
| 9 | 131.49 | 131.58 |
| 12 | 170.51 | 171.32 |
| 16 | 220.31 | 221.13 |
| 17 | 181.88 | 181.88 |

Repeat the preceding 64-client short trace with Transformers 5.27.1
and [llama-server b13394](https://github.com/ggml-org/llama.cpp/releases/tag/b13394)
for macOS arm64 (`f3b8dfce8`). Compare response text to the fresh
automatic parent.

| Server in run order | Output tokens/s | Median per-stream ITL (ms) | Matches |
| --- | ---: | ---: | ---: |
| Parent auto, fresh | 204.58 | 73.28 | 64 |
| Revised auto, fresh | 205.29 | 73.01 | 63 |
| Revised fixed 64 | 219.71 | 263.60 | 56 |
| llama-server, 16 slots | 102.33 | 126.73 | 12 |
| Revised auto, cached | 205.23 | 73.07 | 63 |
| Parent auto, cached | 204.38 | 73.32 | 63 |

All six runs completed 64 requests. Both automatic builds selected
16 slots. Both revised automatic runs matched the cached parent on
every response. Request 39 varied between the two parent runs. Median
prompt reuse was 108 tokens for GoAI and zero for llama-server, so
the HTTP comparison includes different cache behavior and output text.

Mean automatic throughput increased from 204.48 to 205.26 tokens/s
in these runs. This reached 93.42% of fixed 64. The 95% target remains
open and fixed 64 exceeded the balanced 100 ms limit.

### Recurrent traffic and queued prompt reuse (#1928)

Compared with `ccba2c4e7`, the bandwidth estimate for batched recurrent
models now includes one state read and one write per active stream.
With a single measured width, the estimate scales that measurement
by the traffic ratio, including any routed experts. Two or more
measured widths still determine the curve without an extra state charge.
On M2 Pro, an isolated 16-stream DeltaNet update on 32 value heads
of width 128 took 366 µs per layer at 64 threads per group. That is
64 MiB of state reads and writes per layer. Trying 32, 128 and 256
threads gave 367–369 µs. The threadgroup size stays unchanged.

When admission leaves one request running, the scheduler can save
a recurrent checkpoint for the first queued request before the prompts
diverge. This uses the existing checkpoint budget. It requires prompt
reuse on both requests, compatible adapter scales, paged KV and at least
32 shared rows ahead. The queued request still waits for admission.
A later arrival can miss the branch if prefill has already passed it.

Use Go 1.27.5, Transformers 5.27.1 and Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 22,528 shared context tokens, 9,216 per slot, a 256-row microbatch
and a 2 GiB fit target. Disable calibration, speculation and thinking.
Warm up with the first short job and four outputs. Submit eight short
workload questions together, sized to 512 input tokens instead of 128,
with 48 greedy outputs each. Time to first token includes queueing.

With a balanced profile and `--min-stream-tps 27.5`, run two fresh
processes per build. The table shows mean aggregate throughput and
the median of per-stream median inter-token latencies. The floor
corresponds to 36.36 ms between tokens.

| Build | Slots | Median cached tokens | Output tokens/s | ITL (ms) | Streams meeting floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 4 | 492 | 54.79 | 46.34 | 0/16 |
| State estimate alone | 1 | 0 | 14.54 | 31.46 | 16/16 |
| Revised | 1 | 492 | 26.18 | 31.46 | 16/16 |

The explicit speed floor trades aggregate throughput for faster
individual streams. The following latency-profile controls already
used a single slot. Each row represents one run per build.

| Latency profile | Parent tokens/s | Revised tokens/s | Parent median TTFT (s) | Revised median TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Automatic | 14.53 | 26.39 | 11.73 | 6.71 |
| Explicit one slot | 14.55 | 26.40 | 11.73 | 6.64 |

All eight texts matched the corresponding parent in each revised run.
The extra checkpoint can change prefill batch shapes and rounding.

For the default balanced profile, restore automatic calibration and
speculation. Repeat the 64-client short trace with 128 inputs, 256
outputs, 32 arrivals/s and seed 1867. All requests completed. Matches
compare with the fresh automatic parent.

| Build | Slots | Output tokens/s | Median per-stream ITL (ms) | Matches |
| --- | ---: | ---: | ---: | ---: |
| Parent auto | 16 | 205.09 | 73.06 | 64 |
| Revised auto, fresh | 16 | 205.40 | 72.97 | 64 |
| Revised auto, cached | 16 | 205.29 | 73.01 | 64 |
| Revised fixed 64 | 64 | 219.81 | 263.70 | 57 |
| llama-server b13396 | 16 | 102.30 | 126.70 | 12 |

The revised automatic mean reached 93.42% of fixed 64. The 95% target
remains open. Fresh calibration took 18.51 seconds. The arm64
[llama-server b13396](https://github.com/ggml-org/llama.cpp/releases/tag/b13396)
build (`1d6ca271c`) used unified KV and flash attention. Median reused
tokens were 108 for GoAI and zero for llama-server. The comparison
includes differences in cache hits and generated text.

### Keeping queued branches under checkpoint pressure (#1928)

Compared with `802a49612`, later periodic snapshots leave room for a
queued branch under both the per-slot limit and the 256 MiB budget.
A follower that reaches the same branch can retain it for the next
request. The allocator reuses invalidated private state and prefers
a shared checkpoint over an older private prompt at the slot limit.

A partial-page branch also needs a KV page to copy. In the 4,097-token
trace, the pool reached zero free pages with 255 idle pages. The copy
can now recycle an idle page outside the matched chain that has no
recurrent snapshot of its own. This can cost a future cache hit.
If no such page exists, the request can still replay the prompt.

On M2 Pro use Go 1.27.5 and Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use one slot and 12,288 context tokens, with GoAI calibration and
speculation off. Enable prompt caching and request four greedy outputs
with EOS ignored through `/v1/completions`. Compare against arm64
[llama-server b13398](https://github.com/ggml-org/llama.cpp/releases/tag/b13398)
(`4e3b93a46`) with unified KV. Warm up with 12 copies of token 111.

Use separate processes for 1,025-token prompts with two checkpoints
and 4,097-token prompts with each server's default checkpoint limit.
For each process run shared lengths n = 768 then 780. Submit three
requests 75 ms apart. For request i starting at zero, concatenate n IDs
`1000 + (17*j + 301*n) % 8192`, then IDs `12000 + (19*j + 37*i) % 3000`
until one token remains, then ID 3000. Restart j at zero for each segment.
Report the third request's HTTP latency including queueing, in seconds.

With both microbatch limits set to 256, average two parent processes
and use one process each for the final build and llama-server.

| Prompt | Shared | Parent | Revised | llama-server |
| ---: | ---: | ---: | ---: | ---: |
| 1,025 | 768 | 11.79 | 6.11 | 5.40 |
| 1,025 | 780 | 11.59 | 5.73 | 5.40 |
| 4,097 | 768 | 47.53 | 41.83 | 41.17 |
| 4,097 | 780 | 47.32 | 41.47 | 41.18 |

Both followers reused the complete shared prefix in all four revised
cases. The parent reused zero tokens. llama-server reused 765 tokens
on the shorter prompts and zero on the longer ones. All 12 revised
and 12 comparator texts matched the parent.

Repeat once per build without a microbatch override. GoAI selected
512 prefill rows. The table shows third-request latency in seconds.

| Prompt | Shared | Parent | Revised | llama-server |
| ---: | ---: | ---: | ---: | ---: |
| 1,025 | 768 | 10.13 | 5.61 | 6.97 |
| 1,025 | 780 | 10.28 | 5.40 | 6.97 |
| 4,097 | 768 | 38.05 | 33.63 | 40.55 |
| 4,097 | 780 | 38.20 | 33.38 | 40.61 |

GoAI retained the same hit lengths as above. llama-server reused 509
tokens on the shorter prompts and zero on the longer ones. All texts
matched the parent. The relative performance depends on microbatch
size and reuse. This one-slot trace does not measure adaptive throughput.

### Direct quantized prefill between 256 and 511 rows (#1928)

Compared with `11ed71a4e`, M2 Pro now uses the existing 32-row
projection slices for uncached Q4_K and Q6_K batches up to 511 rows
when the earlier row-major path does not apply. This avoids expanding
the entire matrix into a transposed half-precision buffer. The batch
weight cache and the 512-row path retain their previous dispatch.
Increasing the row-major expansion limit also helped at 256 rows but
was slower than direct projection there. Extending it to smaller
batches regressed 128 and 192 rows on Qwen3.5-9B and Qwen3-8B.

On M2 Pro with Go 1.27.5, use two slots with 2,048 context tokens each
and 4,096 pooled KV tokens. Warm up with 256 prompt rows. For each
length n, prefill a fresh sequence with token IDs
`1000 + (17*i + 301*n) % 8192` starting at i = 0. Time prefill alone,
then evaluate token 3000 for a logit comparison. Mean milliseconds
from two fresh processes per build follow. All models use Q4_K_M.

| Model | Rows | Parent ms | Revised ms | Throughput change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 256 | 955.99 | 816.99 | +17.0% |
| Qwen3.5-9B | 384 | 1,322.11 | 1,198.29 | +10.3% |
| Qwen3.5-9B | 448 | 1,490.67 | 1,387.34 | +7.4% |
| Qwen3-8B | 256 | 925.65 | 773.71 | +19.6% |
| Qwen3-8B | 384 | 1,293.11 | 1,156.39 | +11.8% |
| Qwen3-8B | 448 | 1,454.18 | 1,333.69 | +9.0% |
| Qwen2.5-Coder-7B-Instruct | 256 | 872.26 | 739.23 | +18.0% |
| Qwen2.5-Coder-7B-Instruct | 384 | 1,185.63 | 1,103.08 | +7.5% |
| Qwen2.5-Coder-7B-Instruct | 448 | 1,366.07 | 1,290.08 | +5.9% |

The grid also included 128, 192, 320 and 512 rows. In a separate
single pass, Qwen3.5-9B and Qwen3.5-2B covered 257, 288, 319, 351,
385, 416, 480 and 511 rows. The 2B model at 511 rows ran 1% slower.
All 58 paired next-token choices matched. Changing the accumulation
path changes rounding. The largest relative L2 difference in the
logits was 0.000672.

The following SHA-256 values identify the checkpoints.

- `Qwen3.5-2B-Q4_K_M.gguf` — `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
- `Qwen3.5-9B-Q4_K_M.gguf` — `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`
- `Qwen3-8B-Q4_K_M.gguf` — `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`
- `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` — `9a961bb225cb2b9fd84b2297df0d53089895c049d7d9dc5f5f8aebbcd3247872`

Repeat the preceding one-slot queued branch protocol on Qwen3.5-9B
with both microbatch limits fixed at 256. The comparator was
[llama-server b13399](https://github.com/ggml-org/llama.cpp/releases/tag/b13399)
for macOS arm64 (`f25664a24`). Third-request latency in seconds includes
queueing. Average two runs in opposite orders for 1,025-token prompts.
The 4,097-token cases used one run per build.

| Prompt | Shared | Parent | Revised | llama-server |
| ---: | ---: | ---: | ---: | ---: |
| 1,025 | 768 | 6.08 | 5.25 | 5.40 |
| 1,025 | 780 | 5.70 | 5.29 | 5.39 |
| 4,097 | 768 | 41.87 | 36.20 | 41.17 |
| 4,097 | 780 | 41.55 | 36.07 | 41.16 |

All 18 revised and 18 comparator responses matched the parent. Both
GoAI builds reused the full shared prefix. llama-server reused 765
tokens on the shorter prompts and zero on the longer ones. For the
longer prompts, the first requests took about 13.8 seconds on both
revised GoAI and llama-server. The subsequent requests benefited from
GoAI's cache hits. This trace does not measure adaptive concurrency.

### Long-context calibration in a shared KV pool (#1928)

Compared with `b02af9e57`, the calibration grid can shorten a long
probe to the whole pages available per stream. It reserves all twelve
steps and requires at least twice the short context for the reduced
probe. Infeasible points remain estimates. A grouped prompt lookup
that finds no draft now reports its ordinary decode time. Speculative
verification remains excluded.

On M2 Pro with Go 1.27.5, Transformers 5.27.1 and Qwen3.5-9B Q4_K_M
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`),
replay 64 long jobs at 32 arrivals/s with seed 1867, reasoning off,
a 22,528-token pool, 9,216 tokens per request and a 2 GiB fit target.
Use the automatic prefill setting and a four-output warmup. Each job
consumed 8,192 input tokens and generated 32 greedy outputs.

The parent measured only the single-stream long point. At four and
sixteen streams it estimated costs at 36,844 and 147,376 KV tokens,
respectively. The revised grid measured 54.63 ms at 22,508 tokens and
80.41 ms at 22,448 tokens. Both plans had 16 slots. With 16 clients,
the most frequent active width rose from 9 to 12. The fresh run
recorded a mature 12-stream timing bucket and the cached run restored
it. All 64 responses matched the parent in each comparison at this cap.

| Client cap | Build and setting | Output tokens/s | Median per-stream ITL (ms) | Median first token (s) |
| ---: | --- | ---: | ---: | ---: |
| 4 | Revised auto, cached | 32.75 | 58.31 | 41.32 |
| 4 | Revised fixed 4 | 32.72 | 58.40 | 41.38 |
| 8 | Revised auto, cached | 41.63 | 66.09 | 34.54 |
| 8 | Revised fixed 8 | 41.63 | 66.34 | 34.49 |
| 16 | Parent auto, fresh | 40.00 | 89.34 | 35.98 |
| 16 | Revised auto, fresh | 42.74 | 96.20 | 33.84 |
| 16 | Revised auto, cached | 42.76 | 96.24 | 33.83 |
| 16 | Revised fixed 8 | 41.10 | 66.46 | 34.50 |
| 16 | Revised fixed 13 | 43.71 | 98.47 | 34.03 |
| 16 | Revised fixed 16 | 45.68 | 105.11 | 31.51 |
| 64 | Revised auto, cached | 42.80 | 96.33 | 33.98 |
| 64 | Revised fixed 64 | 45.97 | 309.44 | 32.43 |

The automatic mean at 16 clients reached 93.59% of fixed 16. At 64
clients it reached 93.10% of fixed 64. Both automatic runs stayed
below 100 ms median ITL. The 95% throughput target remains open.
These are individual trace replays with substantial prompt reuse.

Three cached launches with the fixed pool printed identical JSON.
To isolate cache overhead, alternate twelve pairs of startup planning
calls with calibration off and with a saved record, reversing the order
each pair. Exclude opening the GGUF and launching the process. Median
added time was 5.59 ms and the maximum was 6.20 ms.

### Stable cached starts below the trained context (#1928)

With no memory overrides, the first calibration-only launch selected
164,000 tokens. Three cache hits then returned 209,408, 209,408 and
209,344. The last change represented only 2 MiB. The planner had
saved a transient maximum when the recovered memory budget still
could not accommodate the full trained context.

When such a pool grows, the planner now leaves up to 64 MiB free
if the gain still exceeds the growth threshold. Replaying the same
budgets in a regression test preserved the recovered preference even
after a 64 MiB drop. A lower live fit still takes precedence. Explicit
pool or context settings bypass this preference.

With the same 9B checkpoint and an empty cache, the revised
`gollama -m <model> --calibrate only` reported 15.47 s of calibration
and 156,704 tokens. Three subsequent launches printed byte-identical
JSON with 196,832 tokens and 16 slots. These live launches used
different available memory than the initial reproduction. A later
16-client server run with automatic memory sizing had room for
195,008 tokens. It completed all 64 long jobs at 42.79 output tokens/s
with 97.35 ms median per-stream ITL and matched all parent texts.

### Long paged decode on M2 Pro (#1928)

Query head pairs replaced this table on December 23, 2026. See
[the notes on paged head pairs](perf-notes-paged-head-pairs.md).

Compared with `5e6ed21dc`, compact paged F16 attention on M2 Pro now
chooses the number of SIMD groups per query head by batch width when
at least 1,280 keys are visible. This applies to 16 query heads, four
KV heads and dimension 256. Q8, contiguous caches and batches above
16 rows retain the existing selection. The threadgroup limit and
keys-per-chunk bound still apply.

For each width from 1 to 16, compare the original eight partitions
against alternatives with shared and independent page tables. The
fastest count did not decrease monotonically with batch width. At
8,193 keys, five groups worked well at four rows but were slower
than eight at six rows. Keep eight at widths 3, 6 and 15. Use 24
and 12 at widths 1 and 2, five at 4, 5 and 10, seven at 7–9, four
at 11–14 and three at 16. The larger single-stream split uses
24,768 bytes of threadgroup memory. Several shared cases slowed
at 1,024 keys, so that length stays on the original path.

On a 19-core M2 Pro with Go 1.27.5, encode three paged attention
calls per measurement using zero-filled F16 pages, with a private
final page for each stream. After warmup take the median of seven
GPU timings and divide by three. The table shows mean microseconds
per call across two process pairs at 8,192 keys.

| Streams | Shared before | Shared after | Independent before | Independent after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 626 | 351 | 651 | 382 |
| 4 | 1,536 | 1,183 | 1,682 | 1,312 |
| 8 | 2,167 | 1,997 | 2,904 | 2,575 |
| 12 | 2,940 | 2,743 | 4,287 | 3,988 |
| 13 | 3,321 | 2,873 | 4,777 | 4,218 |
| 16 | 3,991 | 3,506 | 6,434 | 5,494 |

Partitioning changes floating-point reduction order. A nonzero
fixture compared every output channel at widths 1–16 against a
scalar softmax with repeated shared pages and distinct private
tails. All absolute errors were at most 0.000002.

Use Go 1.27.5, Transformers 5.27.1 and Qwen3.5-9B Q4_K_M
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use a 22,528-token shared pool, 9,216 tokens per slot, a 2 GiB fit
target and a four-output warmup. For single-stream serving use the
first long job from the serving sweep, 8,192 input tokens and 96
greedy outputs. Disable thinking, GoAI calibration and speculation.
Alternate parent, revised, [llama-server b13404](https://github.com/ggml-org/llama.cpp/releases/tag/b13404)
(macOS arm64, `15f00d216`), revised and parent with one slot.
All five responses matched. Average the reciprocal of time per
output token after the first token across processes.

| Server | Decode tokens/s | Mean first token (s) |
| --- | ---: | ---: |
| Parent | 27.03 | 25.60 |
| Revised | 29.12 | 25.61 |
| llama-server | 25.83 | 27.60 |

For concurrency, restore automatic calibration and speculation on
GoAI. Run 64 long jobs with 32 greedy outputs each, 32 arrivals/s and
seed 1867. As in the preceding calibration sweep, the requests share
most of their 8,192-token prompts. Compare automatic throughput with
the highest fixed throughput measured at each client cap, including
fixed runs that exceeded the balanced 100 ms median ITL limit.

| Clients | Automatic tokens/s | Fixed tokens/s | Retained | Automatic ITL (ms) | Fixed ITL (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 33.52 | 33.41 | 100.30% | 55.16 | 55.54 |
| 8 | 42.06 | 42.11 | 99.89% | 64.36 | 64.28 |
| 16 | 44.19 | 46.08 | 95.91% | 95.57 | 102.46 |
| 64 | 44.18 | 46.13 | 95.77% | 95.50 | 309.27 |

Use one cached automatic run at four and eight clients. At 16 clients
average one fresh and two cached runs. At 64 clients average two
cached runs. ITL is the mean of the per-run median stream latencies.
The first 16-client launch was provisional and reached
43.97 tokens/s and 98.46 ms. The next fresh calibration completed in
18.60 seconds. With 16 clients, automatic serving most often ran 13
streams, up from 11 or 12 in the two parent processes, which averaged
42.73 tokens/s. All 64 responses matched the parent in each run.

The fixed controls used as many slots as clients, with two repetitions
at 16 clients. At 64 clients, fixed 16 and 32 also ran, at 46.07 and
29.53 tokens/s respectively. These comparisons cover the long trace
on one 19-core M2 Pro. They do not establish the short or mixed targets.

### Mixed prompts on mapped Q4_K, 2026-12-17 (#1928)

On the 19-core M2 Pro, allow five through eight decode rows to share
a 32-row projection with a long prompt even when the prompt needs
more iterations. The mapped Q4_K gate selects this policy. At higher
widths keep the previous iteration check. Extending the exception
through 16 rows reduced throughput at 16 clients from 140.99 to
138.14 tokens/s. A separate 41–48-row trial reached 136.04 tokens/s.

Compare parent `6d9db45ae` and this change with Go 1.27.5 and
Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use the mixed trace from `internal/benchcompare/serve_compare.py`
with eight clients, 32 arrivals/s, seed 1867, greedy sampling and
thinking disabled. After a four-output warmup, send 62 jobs with
128 input and 256 output tokens and two with 8,192 input and 32
output tokens. Use 22,528 shared KV tokens, 9,216 per slot and a
2,048 MiB fit target. GoAI chose 16 slots, 31 mixed prompt rows
before adjustment and automatic speculation. Fresh calibration took
15.34 s on the revised automatic run. Exclude startup from throughput.

| Server | Output tokens/s | Median stream ITL (ms) | p99 ITL (ms) |
| --- | ---: | ---: | ---: |
| Parent before | 114.37 | 48.77 | 168.56 |
| Revised automatic | 120.61 | 48.89 | 132.97 |
| Revised fixed 8 | 120.60 | 48.98 | 132.94 |
| Parent after | 114.30 | 48.74 | 168.69 |
| llama-server b13406, fixed 16 | 75.54 | 72.43 | 575.42 |

Use [b13406](https://github.com/ggml-org/llama.cpp/releases/tag/b13406)
(`2da4b2ec9`, macOS arm64) with unified KV, all layers on GPU and
flash attention enabled. Each run completed all 64 jobs at the
requested lengths. Automatic throughput rose 5.5% over the parent
mean. The revised server processed 9,988 prompt tokens compared with
10,924 on both parent runs, so prefix reuse contributes to the gain.

Of 64 responses, 57 matched the first parent run byte for byte,
compared with 59 for the parent repeat. In a separate check, compare
four mixed steps and four subsequent teacher-forced steps against
separate prefill and decode at 5, 7 and 8 decode rows. All 172 greedy
choices matched and maximum relative L2 logit error was below 0.00084.
This checks selected shapes only. The fixed eight-slot control is one
comparison point in the wider concurrency sweep.

### Grouping Qwen3.5 DeltaNet prompt scans on Metal (#1928)

Compared with `f16e5ef27`, each recurrent layer prepares independent
prompt spans together and advances their recurrent states in one
dispatch. Each span names its token range, state slot and prior position.
Fresh spans ignore stale history and state. Preparation uses a rectangular
grid, so keep separate preparation when padding would more than double
the work. Single spans and batches above the 256-descriptor inline limit
retain individual dispatches. Decode rows keep their own dispatch.

Repeat the grouped prompt history experiment on the 19-core M2 Pro,
Go 1.27.5, with these Q4_K_M model SHA-256 values.

- Qwen3.5-2B `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
- Qwen3.5-9B `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`

Use 16 slots in reverse order, 512 context tokens per slot and 8,192
shared KV tokens. Time a fresh prefill and an equal-length append
without sampling, then read the next logits. Uneven spans cycle through
one to four tokens. Average the process medians in milliseconds over
three parent and two revised processes, each with four repetitions after
warmup. All 12 shapes matched the parent hashes of float32 logits.

| Model | Slots × rows | Fresh before | Fresh after | Append before | Append after |
| --- | --- | ---: | ---: | ---: | ---: |
| 2B | 1 × 32 | 29.09 | 29.09 | 29.16 | 29.42 |
| 2B | 4 × 8 | 29.35 | 28.68 | 29.53 | 28.57 |
| 2B | 16 × 2 | 31.81 | 29.49 | 34.59 | 30.55 |
| 2B | 16 × 8 | 112.93 | 109.02 | 115.96 | 110.67 |
| 2B | 16 × 16 | 186.66 | 181.49 | 190.32 | 183.08 |
| 2B | 16 × uneven | 43.36 | 40.99 | 46.15 | 42.45 |
| 9B | 1 × 32 | 98.98 | 99.10 | 99.09 | 99.50 |
| 9B | 4 × 8 | 99.62 | 98.67 | 100.96 | 99.57 |
| 9B | 16 × 2 | 104.37 | 100.87 | 110.15 | 105.35 |
| 9B | 16 × 8 | 442.77 | 437.14 | 450.48 | 442.56 |
| 9B | 16 × 16 | 814.84 | 806.68 | 822.55 | 813.76 |
| 9B | 16 × uneven | 157.03 | 153.93 | 163.23 | 158.22 |

For the 64-client short trace, use Transformers 5.27.1, seed 1867,
32 arrivals/s, 128 input and 256 greedy output tokens per request,
22,528 shared context tokens, 9,216 per slot, a 256-row microbatch
and a 2 GiB fit target. Run fresh automatic processes in parent then
revised order, then cached processes in reverse order. Both builds
selected 16 slots and reused 6,767 tokens. All jobs finished at the
requested lengths. Both revised automatic runs matched all 64 initial
parent texts. The second parent run matched 63.

| 9B server | Output tokens/s | Median stream ITL (ms) |
| --- | ---: | ---: |
| Parent automatic, mean | 202.75 | 73.81 |
| Revised automatic, mean | 202.26 | 73.91 |
| Revised fixed 64, one run | 219.96 | 263.53 |

The prompt speedup did not improve this decode-heavy trace. Automatic
throughput fell 0.24% relative to the parent mean and reached 91.95%
of fixed 64, below the 95% goal. Fixed 64 exceeded 100 ms median ITL.

### Compact Q5_K projections and finite Qwen3.5 gates on M2 Pro (#1928)

Compared with `9648d05e1`, Q5_K projections now group four consecutive
input tiles per vector through 64 rows. Previously, a 56-row batch
loaded the activations separately even though a 64-row batch paired
them. The packer now selects the layout independently of the prompt
length, so the Q4_K and Q6_K paths can keep their 32-row slices.
All 317 output hashes matched the parent for 4,096-square projections
at 2–128 rows for Q4_K and Q6_K and 2–64 rows for Q5_K.

Use Go 1.27.5, the 19-core M2 Pro and Qwen3.5-9B-Q4_K_M with SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.
In one process grow the active width through 16, 32, 40, 48, 56 and 64.
Use a fresh set of sequences at each width with 512 context tokens per
slot and an 8,192-token shared pool. Give sequence i four input IDs
`1 + (13*j + 11*i) % 1024` starting at j = 0. Start greedy decoding
with ID `130 + i`, warm up four steps, time 16 steps, and read the
next full logits.

**Correctness.** Two of three parent runs at 48 streams returned all
zero IDs and NaN logits. A diagnostic replay found finite values after
prefill and nonfinite values in the first recurrent layer after one
decode. Using the direct 4,096-to-64 Q8_0 gate through 64 rows fixed
that reproduction. A shorter replay with one decode before reading
logits also exposed nonfinite results at 56 streams. Extending the
gate through 256 rows alone still failed the longer replay. Clearing
the active half output before each uncached Q5_K MPS product at 65–256
rows fixed the observed failures. The underlying MPS cause is unknown.

Three short and three full revised sweeps produced finite logits at
all six widths. Every full sweep matched a finite parent hash of the
generated IDs and final float32 logits. Set `GOAI_TEST_PAGED_QWEN_GGUF`
to this checkpoint to run `TestQwen35DecodeBatchGrowth`.

| Active streams | Parent tokens/s | Revised tokens/s |
| ---: | ---: | ---: |
| 16 | 222.53 | 222.86 |
| 32 | 247.75 | 250.69 |
| 40 | 205.48 | 219.72 |
| 48 | 216.33 | 226.25 |
| 56 | 201.34 | 230.52 |
| 64 | 244.47 | 252.14 |

Use the median across three processes per build, excluding the two
invalid 48-stream parent runs. That row has only one valid parent
measurement. These are isolated decode rates, excluding prefill,
queueing and HTTP work.

For HTTP latency, run one slot with 2,048 context tokens, no media,
one greedy output, EOS ignored and prompt caching disabled. Disable
GoAI speculation and calibration. Use the macOS arm64 release of
[llama-server b13408](https://github.com/ggml-org/llama.cpp/releases/tag/b13408)
(`7dcd1aff8`) with all layers on GPU and flash attention enabled. Run
parent, revised, llama-server, revised and parent. Send six passes
over the listed lengths to `/v1/completions`. Use input IDs
`1000 + (13*j + 73*pass + 29*length) % 8192` with zero-based indices.
Exclude the first pass of each process. Report median milliseconds to
the complete response, ten requests per length for each GoAI build and
five for llama-server.

| Input tokens | Parent | Revised | llama-server |
| ---: | ---: | ---: | ---: |
| 33 | 132.53 | 131.46 | 210.02 |
| 40 | 186.01 | 173.45 | 303.64 |
| 48 | 203.55 | 193.07 | 305.90 |
| 49 | 203.71 | 193.15 | 306.75 |
| 50 | 235.64 | 199.62 | 306.01 |
| 56 | 254.45 | 218.46 | 307.78 |
| 57 | 254.62 | 218.28 | 307.81 |
| 64 | 230.06 | 220.49 | 311.31 |

Including warmup, all 96 revised responses matched the first parent
process. The second parent matched 48 of 48, and llama-server matched
46 of 48. Both the prompt length and single output token were checked
for every response.

Repeat the preceding 64-client short trace with Transformers 5.27.1
and fresh calibration. Parent and revised automatic serving both
chose 16 slots and reused 6,767 tokens. They reached 205.11 and
205.36 output tokens/s with median per-stream ITL of 73.09 and
73.05 ms. Revised fixed 64 reached 227.10 tokens/s at 255.43 ms.
All requests completed at the expected lengths. Revised automatic
and fixed 64 matched 63 and 57 of the 64 parent texts respectively.
Automatic serving retained 90.4% of fixed throughput in this run.
The wider projection gains do not resolve the 95% admission target.

### Sharing Q4_K and Q6_K weights through eight tiles on M2 Pro (#1928)

Compared with `41c2623a8`, the compact Metal path now uses up to
eight token tiles per weight load. Projections with at least 4,096
outputs can share up to 64 rows. At 65–128 rows an even tile count
allows two equal slices to use one packed activation buffer. Other
longer batches split on eight-row boundaries. Narrow outputs retain
16-row slices for even tile counts above three. This avoids the
slowdowns observed with one large slice on small matrices.

Use the preceding Qwen3.5-9B Q4_K_M checkpoint and decode protocol
on the 19-core M2 Pro with Go 1.27.5. Run parent, revised, revised,
parent, parent and revised. Median aggregate decode rates exclude
prompt processing. All final logits were finite. Generated token IDs
and final float32 logits matched across all six processes at every
width. A separate 4,096-square projection sweep matched the parent
bit for bit on all 317 widths and formats from the preceding section.

| Streams | Parent tokens/s | Revised tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 16 | 222.28 | 222.63 | +0.16% |
| 32 | 250.53 | 258.10 | +3.03% |
| 40 | 219.71 | 261.18 | +18.87% |
| 48 | 226.15 | 266.71 | +17.94% |
| 56 | 230.63 | 270.31 | +17.20% |
| 64 | 251.15 | 267.06 | +6.34% |

Repeat the preceding one-output HTTP comparison, replacing the
comparator with macOS arm64 [llama-server b13409](https://github.com/ggml-org/llama.cpp/releases/tag/b13409)
(`e2dd959de`). The table gives median milliseconds. Both revised
processes matched all 48 parent responses including warmup. The
comparator matched 46.

| Input tokens | Parent | Revised | llama-server |
| ---: | ---: | ---: | ---: |
| 33 | 131.44 | 128.46 | 210.08 |
| 40 | 173.41 | 149.23 | 304.12 |
| 48 | 192.72 | 168.45 | 304.93 |
| 49 | 193.15 | 168.76 | 305.98 |
| 50 | 199.55 | 187.55 | 305.84 |
| 56 | 218.17 | 188.10 | 306.62 |
| 57 | 218.26 | 188.50 | 308.57 |
| 64 | 220.24 | 206.46 | 310.97 |

With 9–16 decoding rows, the mapped dense Qwen3.5 path now allows
a combined projection of up to 48 rows. Compare separate and combined
steps at (decode, prompt) widths (9, 32), (10, 31), (12, 31), (15, 26),
(15, 31) and (16, 32). Use 256 prior tokens per decode slot and
512 or 7,168 prior tokens for the prompt. After one warmup, alternate
order and compare five-sample medians. Separate time divided by
combined time ranged from 1.069 to 1.103. In a separate quality test,
all 640 greedy choices matched over four mixed steps and four subsequent
teacher-forced steps. Maximum relative L2 logit error was 0.00153.

For serving, use Transformers 5.27.1, seed 1867, 32 arrivals/s, a
256-row microbatch, 22,528 shared context tokens, 9,216 per slot
and a 2 GiB fit target. Use greedy sampling, automatic speculation,
thinking disabled and a four-output warmup. The mixed trace has
62 jobs of 128 input and 256 output tokens and two of 8,192 input
and 32 output tokens. The short trace has 64 jobs of 128 input and
256 output tokens. Every request finished at the expected length.

| Mixed, 16 clients, in run order | Tokens/s | Median stream ITL (ms) | p99 ITL (ms) | Parent texts matched |
| --- | ---: | ---: | ---: | ---: |
| Revised projections only | 143.64 | 73.07 | 190.35 | 63 |
| Revised with wider mixed steps | 148.78 | 73.15 | 177.23 | 57 |
| Parent | 142.56 | 73.04 | 192.73 | 64 |
| Revised with wider mixed steps, cached | 148.89 | 73.02 | 177.51 | 58 |

All four automatic runs chose 16 slots and reused 14,547 tokens.
Fresh revised calibration took 18.59 s. Combining steps changes
batch shapes and can change generated text despite the controlled
greedy matches above.

| Short, 64 clients | Tokens/s | Median stream ITL (ms) | Parent texts matched |
| --- | ---: | ---: | ---: |
| Parent automatic, cached | 205.41 | 73.03 | 64 |
| Revised automatic, cached | 205.90 | 73.03 | 63 |
| Revised fixed 64 | 246.58 | 236.11 | 59 |

The revised automatic plan retained 83.5% of fixed 64 throughput.
The wider kernels raised fixed throughput more than automatic
throughput. The 95% target remains open, and fixed 64 exceeded
the balanced 100 ms limit.

### Short prompt stalls at 9–16 active decodes on M2 Pro (#1928)

Compared with `ff09edbc7`, a mapped dense Qwen3.5 batch with two active
decode tiles can use a third tile for short appends. Apply this bound
only when the longest remaining prompt fits within the mixed prompt
limit of at most 32 rows. Longer prompts keep the previous policy.
For a 19-row append with 15 decodes the first pass now takes nine
prompt rows instead of 17. This can add iterations but avoids the
longer pauses from processing four tiles at once.

Repeat the preceding short trace on the 19-core M2 Pro with Go 1.27.5,
Transformers 5.27.1 and Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 64 clients, 64 requests, 128 input and 256 greedy output tokens,
seed 1867, 32 arrivals/s, 22,528 shared context tokens, 9,216 per slot,
a 2 GiB fit target and a 256-row GoAI microbatch. GoAI used automatic
speculation. The macOS arm64 [llama-server b13409](https://github.com/ggml-org/llama.cpp/releases/tag/b13409)
(`e2dd959de`) used 16 slots, unified KV and flash attention. Every
run completed at the expected lengths with 16,320 inter-token gaps.

| Server | Output tokens/s | Median stream ITL (ms) | p99 ITL (ms) | Gaps over 100 ms |
| --- | ---: | ---: | ---: | ---: |
| Parent fresh | 205.69 | 73.09 | 115.29 | 722 |
| Revised provisional | 204.54 | 73.06 | 97.17 | 58 |
| Parent cached | 205.82 | 73.07 | 115.45 | 722 |
| Revised fresh | 204.67 | 73.01 | 96.75 | 58 |
| llama-server | 102.29 | 126.77 | 132.63 | 16,320 |

The automatic GoAI runs chose 16 slots and 31 mixed prompt rows.
The revised runs traded 0.6% of mean throughput for 92% fewer gaps
over 100 ms. Time to first token at p99 rose from about 59.0 to
59.6 seconds including queueing. Both revised runs matched 58 of
64 initial parent texts, the parent repeat matched 63 and llama-server
matched 12. Median cached prompt tokens were 108 for GoAI and zero
for llama-server. The comparison includes differences in prompt
reuse and generated text.

A separate check compared 24-row mixed steps with separate prompt
and decode passes at 9, 10, 12, 14, 15 and 16 decode rows. All 632
greedy choices matched across four mixed and four teacher-forced
steps per width. The maximum relative L2 logit error was below 0.00153.

One revised fixed 64-slot run delivered 246.30 tokens/s at 236.00 ms
median per-stream ITL. Mean automatic throughput was 83.1% of this
control. The 95% target remains open. In a separate 16-client mixed
replay of the same scheduling rule, throughput was 148.53 against
148.68 tokens/s on the parent. P99 ITL was 177.56 against 178.38 ms
and 56 of 64 response texts matched.

### Short calibration points in small shared KV pools (#1928)

Compared with `ad4688a59`, short decode probes divide whole KV pages
among the active streams before setting their starting positions.
The usual midpoint of 512 needs room for five subsequent steps.
When each stream has exactly 16 pages of 32 tokens, start at 500
and measure the midpoint at 507. The cost fit receives the actual
total KV length. A width without a page for every stream remains
estimated. The three warmup and nine timed steps, throughput gain
requirement and latency floor are unchanged.

Use Go 1.27.5, Transformers 5.27.1, the 19-core M2 Pro and
Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Run the short trace with 16 clients, 8,192 shared context tokens,
4,096 per slot, a 2 GiB fit target and a 256-row GoAI microbatch.
After a four-output warmup, send 64 requests with 128 input and
256 greedy output tokens, 32 arrivals/s, seed 1867 and thinking off.
GoAI uses automatic speculation. The macOS arm64 release of
[llama-server b13409](https://github.com/ggml-org/llama.cpp/releases/tag/b13409)
(`e2dd959de`) uses unified KV, 16 slots and flash attention.

The parent measured through eight streams and estimated 52.70 ms
at 16. The revised calibration measured 74.55 ms at 16 streams and
8,112 KV tokens, 96.55 ms at 17 and 8,075 tokens, and 126.33 ms at
32 and 8,032 tokens. The seventeenth stream reduced total throughput.
Fresh automatic calibration grew from 14.14 to 17.51 seconds.

| Server in run order | Slots | Output tokens/s | Median stream ITL (ms) | p99 ITL (ms) | Median first token (s) | Initial parent texts matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent fresh | 8 | 153.76 | 48.54 | 106.78 | 40.32 | 64 |
| Revised fresh | 16 | 204.24 | 73.08 | 96.66 | 21.31 | 59 |
| Revised fixed 16 | 16 | 204.50 | 73.02 | 96.71 | 21.19 | 55 |
| llama-server | 16 | 102.35 | 126.45 | 191.06 | 46.86 | 10 |
| Revised cached | 16 | 204.65 | 72.97 | 96.93 | 21.18 | 58 |
| Parent cached | 8 | 154.19 | 48.47 | 106.61 | 40.28 | 60 |

All requests completed at the expected lengths. First token includes
queueing. Median cached prompt tokens were 108 for GoAI and zero
for llama-server. Mean automatic throughput rose 32.8% and reached
99.97% of fixed 16 in this pool. This comparison covers one fixed
width and does not establish the full concurrency sweep.

Three subsequent `--calibrate only` cache hits returned identical JSON
with 16 slots. A separate fresh control used 22,528 shared tokens and
9,216 per slot. Both builds chose 16 slots, 256 standalone prefill
rows and 31 mixed prompt rows. Calibration took 18.65 seconds on the
parent and 18.63 seconds on the revised build.

### Separating calibration budgets in the cache (#1928)

At `0b5064c5a`, a clean probe with `--calibrate-budget 5s` measured
through four streams on Qwen3.5-9B. Both subsequent default-budget
starts reused those measurements and selected four slots. Starting
with an empty cache at the default budget selected 16. A separate
3.5-second trial was provisional and correctly left no cache entry.

The cache key now includes the parsed duration. In a fresh cache,
run `--calibrate only` with `5s`, `5000ms`, the default, `20s`,
the default again and `5s`. The two fresh probes took 4.41 and
17.52 seconds. The second launch reused the short probe, both later
20-second launches reused the 16-slot plan, and returning to five
seconds restored the four-slot plan. Each distinct budget pays its
own first-start cost and keeps separate live observations.

Repeat the preceding 16-client short trace with the same 8,192-token
pool, 4,096 tokens per slot, 256-row GoAI microbatch and 2 GiB fit
target. Use the same Qwen3.5-9B-Q4_K_M checkpoint, M2 Pro, Go 1.27.5,
Transformers 5.27.1 and macOS arm64 llama-server b13409. Start both
automatic builds with the default budget after the short and default
probe sequence above. Report serving time separately from calibration.

| Server | Slots | Output tokens/s | Median stream ITL (ms) | Median first token (s) | Parent texts matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent automatic | 4 | 83.37 | 46.19 | 85.64 | 64 |
| Revised automatic | 16 | 204.42 | 73.01 | 21.43 | 57 |
| llama-server | 16 | 103.06 | 126.40 | 46.63 | 11 |
| Revised fixed 16 | 16 | 204.61 | 73.08 | 21.22 | 56 |

All 64 requests completed at 128 input and 256 output tokens each.
First token includes queueing. Median cached prompt tokens were 108
on GoAI and zero on llama-server. Automatic serving reached 99.91%
of fixed 16. The gain over the parent applies to a cache primed with
the shorter budget. A full calibration on a clean cache already
selected 16 slots on the parent.

### Explicit row budgets during calibration and serving (#1928)

At `3ae2c3adc`, `-ub 8` limited the scheduler to eight rows but
calibration still measured up to 32 streams and the automatic plan
reserved 16 slots. Each Qwen3.5-9B slot accounts for 50.25 MiB of
recurrent state. Eight unused slots therefore accounted for 402 MiB
in the plan. Subtracting all reserved slots from the eight-row
budget also left just one prompt row per mixed iteration.

Use the effective explicit row limit for the cache key, automatic
slots, decode probes, prompt probes and speculative scheduling.
Measure the exact limit when it falls between grid points through
64 streams. For mixed steps, the scheduler already subtracts the
active decode rows. Reserve all slots statically only when scratch
is smaller than the token budget. At eight rows, one active decode
can now share a step with seven prompt rows.

On the 19-core M2 Pro, use Go 1.27.5, Transformers 5.27.1 and
Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Repeat the 16-client short trace with 8,192 shared context tokens,
4,096 per slot, a 2 GiB fit target and `-ub 8`. Use 32 arrivals/s,
seed 1867, thinking off and a four-output warmup. Every request
consumed 128 input tokens and generated 256 greedy outputs. Both
automatic builds peaked at eight active requests, reused 6,175
prompt tokens per run and used automatic speculation.

| Server | Slots | Output tokens/s | Median stream ITL (ms) | p99 ITL (ms) | Median first token (s) | Initial parent texts matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent fresh | 16 | 96.67 | 48.36 | 52.79 | 84.37 | 64 |
| Revised fresh | 8 | 143.54 | 48.58 | 52.64 | 46.86 | 58 |
| Parent cached | 16 | 96.60 | 48.46 | 52.50 | 84.49 | 64 |
| Revised cached | 8 | 143.59 | 48.57 | 52.61 | 46.84 | 60 |
| llama-server b13409 | 8 | 72.21 | 71.97 | 135.24 | 93.79 | 13 |
| Revised fixed 8 | 8 | 143.97 | 48.54 | 52.53 | 45.90 | 58 |

The macOS arm64 [llama-server b13409](https://github.com/ggml-org/llama.cpp/releases/tag/b13409)
(`e2dd959de`) run used unified KV, flash attention and all layers on GPU.
Median cached prompt tokens were 108 for GoAI and zero for llama-server.
First token includes queueing. Mean automatic throughput rose 48.6% and
reached 99.72% of fixed eight. These results apply to the eight-row
limit. They do not measure unrestricted concurrency.

Fresh automatic calibration fell from 17.88 to 17.07 seconds. Both
`-b 8` and `-b 16 -ub 8` reused the revised cache. With `-ub 12`, the
planner measured twelve streams and chose ten slots. A subsequent
`-b 12` reused that plan. With `-ub 256` the planner chose 16 slots and
31 mixed prompt rows. Explicit `-np 16 -ub 8` retained 16 slots and
an eight-row budget.

### Measuring the ninth stream with a partial second tile (#1928)

At `7473ca615`, an explicit 12-row limit measured eight streams at
49.46 ms and twelve at 71.40 ms on Qwen3.5-9B. Linear interpolation
spread the cost of the second eight-row tile across four streams.
The automatic plan selected eleven slots. When an explicit budget
ends at 10–12 rows, calibration now also probes nine streams after
the endpoint. A nine-row budget already measures that point. The
extra sample uses the existing deadline, warmups and drift check.

Use the 19-core M2 Pro, Go 1.27.5 and Qwen3.5-9B-Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
For isolated greedy decoding, use 16 slots, 512 context tokens per
slot and an 8,192-token shared pool. Give sequence i the 128 IDs
`1 + (13*j + 11*i) % 1024` starting at j = 0. Start with ID
`130 + i`, warm up eight steps and time 32. The two processes
matched generated IDs and finite final float32 logits at each width.

| Streams | First tokens/s | Second tokens/s |
| ---: | ---: | ---: |
| 8 | 164.62 | 164.17 |
| 9 | 131.63 | 131.05 |
| 10 | 144.87 | 144.85 |
| 11 | 157.08 | 157.27 |
| 12 | 170.79 | 170.82 |
| 13 | 183.22 | 183.22 |
| 14 | 195.29 | 195.87 |
| 15 | 208.17 | 207.43 |
| 16 | 219.09 | 219.18 |

Repeat the preceding short serving trace with 16 clients and
`-ub 12`. The revised startup measured 49.23 ms at eight streams,
68.99 ms at nine and 71.13 ms at twelve. The ninth stream reduced
aggregate throughput, so the existing admission policy stopped at
eight slots. Fresh calibration took 10.72 seconds versus 18.58 on
the parent. The revised probe completed one speculation comparison
instead of two within its budget.

| Server | Slots | Output tokens/s | Median stream ITL (ms) | Median first token (s) | Initial parent texts matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent fresh | 11 | 143.62 | 69.55 | 40.13 | 64 |
| Parent fixed 8 | 8 | 147.33 | 48.61 | 44.07 | 58 |
| Parent fixed 12 | 12 | 149.70 | 70.17 | 40.31 | 61 |
| Revised fresh | 8 | 147.76 | 48.36 | 43.92 | 58 |
| Revised cached | 8 | 147.87 | 48.40 | 43.77 | 57 |
| Parent cached | 11 | 144.89 | 69.51 | 39.64 | 61 |
| Revised fixed 12 | 12 | 149.63 | 70.22 | 40.29 | 60 |
| llama-server b13411 | 8 | 76.01 | 71.58 | 88.31 | 12 |

Use Transformers 5.27.1 and the macOS arm64 release of
[llama-server b13411](https://github.com/ggml-org/llama.cpp/releases/tag/b13411)
(`f48d38cc2`) with eight slots, unified KV and flash attention.
Every run completed 64 requests at the expected input and output
lengths. Median prompt reuse was 108 tokens for GoAI and zero for
llama-server. The comparison includes differences in generated text.

Averaging fresh and cached automatic runs, output throughput rose
2.47% and median stream ITL fell 30.42%. Median time to first token
including queueing rose from 39.88 to 43.84 seconds. Revised automatic
serving reached 98.79% of revised fixed twelve on this trace. Separate
startup checks selected eight slots at limits of ten and eleven,
thirteen at thirteen and sixteen at sixteen. Explicit `-np 12` retained
twelve slots. This change does not affect the unrestricted grid.

### Calibration with a fixed speculation mode (#1928)

At `98c2829ae`, startup compared adaptive prompt lookup with ordinary
decode even when a fixed mode made the result irrelevant. The revised
planner passes the lookup prompt only for automatic speculation.
All modes still use the same decode tokens, including distinct tokens
for routing experts. The cache key includes the parsed mode so that
an abbreviated probe cannot suppress a later automatic comparison.

Use Go 1.27.5 on the 19-core M2 Pro with these Q4_K_M model hashes.

- Qwen3.5-9B `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`
- Qwen3.5-2B `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`

For each process use a new calibration directory, disable media and
set `--speculative off` on GoAI. Give 9B an eight-row microbatch,
8,192 shared context tokens, 4,096 tokens per slot and a 2 GiB fit
target. Leave 2B sizing automatic. For each model run parent,
revised, revised and parent. Between the two revised 9B runs, launch
[llama-server b13411](https://github.com/ggml-org/llama.cpp/releases/tag/b13411)
(macOS arm64, `f48d38cc2`) with eight slots, the same microbatch and
context limits, unified KV, all layers on GPU and flash attention.

Poll health every 50 ms, then send three greedy requests for 16
outputs with prompt caching disabled and EOS ignored. For request j
use 32 input IDs `1000 + (13*i + 73*j) % 8192`, starting both indices
at zero. Report mean seconds from process launch to each milestone,
including first calibration and server warmup. These timings do not
assume a cold filesystem cache.

| Model | Server | Ready (s) | First response complete (s) |
| --- | --- | ---: | ---: |
| 9B | Parent | 17.43 | 18.10 |
| 9B | Revised | 5.44 | 6.12 |
| 9B | llama-server | 6.96 | 7.79 |
| 2B | Parent | 17.72 | 17.91 |
| 2B | Revised | 16.75 | 16.93 |

All twelve revised responses and three llama-server responses matched
their initial parent texts and usage. In separate calibration-only
runs with speculation disabled, the parent recorded lookup comparisons
at one and four streams for 9B and one stream for 2B. The revised
build recorded none. Switching to automatic mode calibrated those
widths and subsequent starts reused the appropriate cache for each
mode. Switching modes now incurs a first calibration per distinct mode.

With automatic sizing and speculation disabled, a separate 9B
calibration-only control measured 18.70 seconds on both builds.
The parent already had insufficient time for a lookup comparison
after the larger grid. The eight-row startup gain therefore applies
only when the parent would run unused comparisons.

For the unrestricted 9B short trace, use Transformers 5.27.1, 64
clients, 64 requests, 32 arrivals/s, seed 1867, 128 input and 256
greedy output tokens with thinking off. Leave context, batch size,
fit margin and speculation automatic. Warm up with four outputs.
The fresh automatic parent and revised runs reached 204.45 and
204.15 tokens/s with 73.09 and 73.19 ms median stream ITL. Both
selected 16 slots and all 64 texts matched. A provisional revised
run reached 204.62 tokens/s with 63 matching texts. Revised fixed
64 reached 246.46 tokens/s at 236.03 ms and matched 57 parent
texts. Fresh automatic throughput retained 82.8% of fixed 64.
This leaves the 95% target open.

### Switching memory fit settings on 2026-12-17

Compare parent `914c864a7` with the fit-key change on the 19-core M2 Pro,
Go 1.27.5, Transformers 5.27.1, Qwen3.5-9B-Q4_K_M.gguf (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use separate empty cache directories and `--no-kv-unified`. Run
`--calibrate only --fit-ctx 32768`, then repeat twice without the
minimum. Both builds initially measured eight slots in 14.63 s.
The parent reused eight slots twice. The revised server measured
16 in 18.86 s, then reused 16. Restoring the minimum with `-fitc`
and removing it again retrieved eight and 16 from cache respectively.
A clean parent start without the minimum also measured 16 in 18.90 s.
The change prevents a stale limit after switching settings. It adds
one cold probe for each distinct configuration.

Replay the short trace above at client cap 16 with 64 requests.
Use the cached automatic plans after removing the minimum. Compare
with llama-server b13412 (`4fd791031`), the latest published macOS
arm64 build at measurement time, using `-ngl all --parallel 16
--ctx-size 8192 --no-kv-unified --flash-attn on --reasoning off`.
All requests fit within its 512 tokens per slot. GoAI selected context
from live memory. These runs compare serving configurations with
different cache capacities.

| Server | Slots | Context/slot | Output tok/s | Median stream ITL (ms) | p99 ITL (ms) | Median TTFT (s) | Texts matching parent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 8 | 39585 | 142.08 | 49.92 | 145.98 | 43.82 | 64/64 |
| Revised | 16 | 18731 | 180.81 | 74.72 | 132.26 | 26.35 | 62/64 |
| llama-server | 16 | 512 | 103.96 | 125.99 | 130.58 | 46.21 | 12/64 |

All requests returned 256 tokens. Throughput rose 27.3% over the
matched parent with a higher median interval between tokens. These
are single runs with different generated texts. In an earlier pair,
available memory differed enough to start the parent at four slots
and the revised build at eight. The resulting 77.07 and 180.84 tok/s
are excluded from the matched comparison. This test leaves the
unrestricted 64-client target open.

### Q4_K byte positions at 9–24 rows on M2 Pro (#1928)

Compared with `56d9d555b`, the mapped Q4_K kernel for two or three
eight-row tiles masks both values in their original positions. The
second value uses a factor of 1/256 before subtracting the minimum.
The factor is exact in float32. Sharing inputs across two output tiles
instead slowed the 4096-square projection at 16 rows from 139 to 168 µs,
so each SIMD group still computes one output tile.

Use Go 1.27.5 on the 19-core M2 Pro with Qwen3.5-9B-Q4_K_M.gguf
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 64 decoder slots with 512 context per slot and 8192 shared KV
tokens. Prefill four tokens per slot and decode 20 greedy steps,
timing the last 16. The table gives median aggregate tokens/s over
four processes per build in two blocks of parent, revised, revised,
parent. The first block also tested another unpacking order between
the parent and revised runs. All generated IDs and final float32
logits matched across builds and all logits were finite.

| Streams | Parent | Revised | Change |
| ---: | ---: | ---: | ---: |
| 8 | 167.15 | 166.85 | −0.18% |
| 9 | 132.36 | 133.59 | +0.93% |
| 16 | 222.79 | 224.13 | +0.60% |
| 24 | 244.21 | 245.25 | +0.42% |
| 32 | 257.96 | 257.94 | −0.01% |

The 8- and 32-stream paths are unchanged controls. All 317 output
hashes also matched for 4096-square projections at widths 2–128
for Q4_K and Q6_K and 2–64 for Q5_K.

Replay the short trace once per configuration with Transformers
5.27.1, 64 clients, 64 requests, seed 1867, 32 arrivals/s, 128 input
and 256 greedy output tokens, thinking off and a four-output warmup.
Use fresh automatic calibration and context on GoAI. The last GoAI
run sets only the parallelism override. Run llama-server b13412
(`4fd791031`) with 16 slots, 8192 unified context tokens, full
offload and flash attention. GoAI selected shared pools of 211744,
210496 and 130656 tokens respectively.

| Server | Slots | Output tok/s | Median stream ITL (ms) | p99 ITL (ms) | Parent texts matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent auto | 16 | 203.59 | 73.30 | 96.83 | 64/64 |
| Revised auto | 16 | 205.20 | 72.85 | 96.47 | 63/64 |
| Revised fixed | 64 | 246.39 | 235.96 | 307.39 | 56/64 |
| llama-server | 16 | 102.40 | 126.70 | 132.41 | 11/64 |

All 64 requests completed at the expected lengths in each run.
Median cached prompt tokens were 108 for GoAI and zero for llama-server.
Cache capacity and generated text also differed.
The automatic runs calibrated in 18.64 and 18.62 seconds. Revised
auto reached 83.3% of fixed 64 on this trace. The 95% target remains
open, and fixed 64 exceeded the 100 ms median stream interval budget.

### Scaling the Q6_K bias at 9–24 rows on M2 Pro (#1928)

Compared with `22f9a8470`, compute the scaled offset once for the
two six-bit values in each word. The half block multiplier has at most
11 significant bits. Multiplying it by a signed byte and a six-bit
level takes at most 24 significant bits, and scaling by 32 is exact.
The one-tile projection still subtracts the bias before scaling.

Use the same M2 Pro, Go 1.27.5 and Qwen3.5-9B Q4_K_M checkpoint as
above. Time nine Metal passes after warmup and take the median per
resident matrix, then the median across two processes per build.
The table reports microseconds with expanded weight caching disabled.

| Outputs × inputs | Rows | Parent | Revised |
| --- | ---: | ---: | ---: |
| 4096 × 12288 | 16 | 421.87 | 409.64 |
| 4096 × 12288 | 17 | 568.24 | 563.02 |
| 248320 × 4096 | 16 | 7463.58 | 7297.38 |
| 248320 × 4096 | 17 | 10022.96 | 9970.50 |

Repeat the preceding greedy decode protocol with four processes per
build. Run parent, revised, revised, parent, then reverse the build
order. All generated ID and final logit hashes matched, with no
nonfinite logits. All 317 projection hashes also matched the parent.

| Streams | Parent tokens/s | Revised tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 16 | 224.01 | 225.02 | +0.45% |
| 17 | 181.69 | 181.89 | +0.11% |
| 20 | 209.54 | 209.89 | +0.17% |
| 24 | 245.08 | 245.47 | +0.16% |
| 32 | 258.14 | 258.06 | −0.03% |

The unchanged 32-stream path is a control. Opening the third tile
at 17 streams still reduces aggregate throughput. The revised 24-row
rate recovers once the tile is full, but admitting the seventeenth
stream would violate the incremental throughput requirement.

Repeat the preceding 64-client short trace with Transformers 5.27.1
and llama-server b13413 (`b8d32bd4f`). GoAI selected shared KV pools
of 234080, 219840 and 156416 tokens respectively. All requests
completed at the expected lengths. Both automatic runs chose 16
slots and calibrated in 18.67 and 18.69 seconds.

| Server | Output tok/s | Median stream ITL (ms) | p99 ITL (ms) | Parent texts matched |
| --- | ---: | ---: | ---: | ---: |
| Parent auto | 205.79 | 72.64 | 96.33 | 64/64 |
| Revised auto | 206.61 | 72.33 | 96.86 | 64/64 |
| Revised fixed 64 | 246.54 | 235.99 | 311.70 | 56/64 |
| llama-server, 16 slots | 102.44 | 126.65 | 132.52 | 11/64 |

These are single HTTP runs. Median prompt reuse was 108 tokens for
GoAI and zero for llama-server. The comparison includes differences
in cache capacity and output text. Automatic throughput reached
83.8% of fixed 64, leaving the 95% target open.

### Waiting queue under KV pressure (#1928)

Compared with `6bc265e3a`, cancellation wakes the scheduler and marks
the queue for one scan. The scheduler checks the head before admission
even when the callback has yet to run. After a KV retry it processes
cancellations while waiting for a running slot to drain. Retries can
temporarily push the queue above MaxWaiting. New submissions then
receive ErrBatchQueueFull until the queue drops below the limit.

On M2 Pro with Go 1.27.5, run `BenchmarkBatchAdmissionBlocked` with
16 active sequences and an admission hook that holds the next request.
Median nanoseconds per admission check over five 300 ms runs follow.
Neither build allocated on the measured path.

| Waiting | Parent | Revised |
| ---: | ---: | ---: |
| 0 | 23.89 | 11.59 |
| 16 | 61.23 | 26.35 |
| 64 | 174.20 | 26.36 |
| 1024 | 3211.00 | 27.15 |

For a serving control, run `BenchmarkMetalBatchSchedulerStaggered`
on TinyLlama Q4_K_M (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`).
Use three iterations per process in parent, revised, revised, parent
order. Parent rates were 53.24 and 53.12 tokens/s, revised rates
53.30 and 53.27. The small queue savings have little effect on
end-to-end generation in this eight-request workload.

### Explicit zero microbatch on M2 Pro (#1928)

Compared with `af571bee6`, `--ubatch-size 0` keeps automatic sizing
for memory fitting and calibration. The planner still reports the
explicit flag. A separate batch limit still applies. In a constrained
Qwen MoE planner fixture the parent refused a 4096-token context
because it required 512 scratch rows. Automatic fitting now chooses
256 rows and preserves the context. A fixed 512-row request still
fails at the same budget.

Use Go 1.27.5, the 19-core M2 Pro and Qwen3.5-9B-Q4_K_M.gguf
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Start with an empty cache per build. Time the entire `--calibrate only`
process, varying only the microbatch argument in the order shown.

| Argument | Parent wall time | Revised wall time |
| --- | ---: | ---: |
| Omitted, cold | 20.503 s | 19.962 s |
| `-ub 0` | 19.979 s | 0.084 s |
| `--ubatch-size 0` | 0.089 s | 0.080 s |
| Omitted again | 0.083 s | 0.085 s |

The parent calibrated twice, taking 18.965 and 18.651 seconds in
the probe. The revised probe took 18.652 seconds. All three revised
cache hits selected 16 slots, 215520 shared KV tokens, 256 prompt
rows and 31 mixed rows. Only the explicit flag report differed.
In a separate revised run the first probe was provisional. The
subsequent `-ub 0` probe was fresh, and both following starts hit
its cache, including the one with the option omitted.

Using the saved record, alternate twelve pairs of planning calls
with calibration off and cached, reversing order each pair. With
the model already open, median added time was 5.29 ms and the
maximum was 11.20 ms. This measures startup overhead only.

### Preserving target context with a separate draft (#1928)

Compared with `c7564fcd3`, reserve the target's automatic minimum
before extending the draft. The target continues decoding when the
draft runs out of context. Test on a 19-core M2 Pro with Go 1.27.5.

| GGUF | SHA-256 |
| --- | --- |
| Qwen3-8B-Q4_K_M | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| Qwen3-4B-Instruct-2507-Q4_K_M | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |

For a controlled planning comparison, use these GGUF profiles with
32 GiB physical RAM, a 24 GiB Metal budget, the default 3.2 GiB margin,
F16 KV and `--fit-ctx 40960 --spec-type draft-simple`. Vary available
host memory in 1 GiB steps. These are simulated budgets.

| Available GiB | Parent target | Revised target | Revised draft |
| ---: | ---: | ---: | ---: |
| 15–16 | No fit | No fit | — |
| 17 | No fit | 40960 | 5202 |
| 18 | No fit | 40960 | 12484 |
| 19 | No fit | 40960 | 19765 |
| 20 | No fit | 40960 | 27047 |
| 21 | No fit | 40960 | 34329 |
| 22–24 | 40960 | 40960 | 40960 |

Time only the draft reservation with a 15 GiB net budget and 512
scratch rows. Take medians of five 250 ms runs. With `-c 8192`
the full draft fit on the first try, reducing 59.73 µs to 4.77 µs
and 1018 allocations to 87. With automatic context and the 40960
minimum the search took 71.06 µs on the parent and 73.34 µs on the
revised build. The parent reservation left too little for the target.

On live hardware use `--calibrate off --fit-ctx 40960 --kv-type q8
-ctkd q8_0 --spec-type draft-simple --spec-draft-p-min 0` with the
4B draft. With 15.23 GiB available, the server selected 40960 target
and 21664 draft tokens. A single completion with 40928 token IDs
and 32 greedy outputs finished in 311.35 seconds. System pageouts
and swapouts were unchanged. This tests target fallback beyond the
draft context. The F16 pair did not fit 40960 in the live test.
With a 32768 minimum and 15.20 GiB available the F16 pair served
a five-token prompt and generated 32 tokens with a 424-token draft.

For cache identity use `-c 8192 --calibrate only --calibrate-budget 6s`.
The parent reused a Q8 draft measurement for F16 despite a change
from 3.14 to 3.67 GiB reserved. The revised server measured F16
and Q8 separately in 5.536 and 5.530 seconds. Switching from
`-ctkd q8_0` to `--spec-draft-type-v q8_0` hit the Q8 cache.
Removing the option hit the original F16 cache.

### Direct Metal working-set calculations and Mixtral (#1928)

Compared with `857ae252a`, the planner computes the minimum budget
from the same profile and scratch reservations used to size a decoder.
This replaces a 63-step budget search inside each draft length trial.
Repeat the preceding Qwen3-8B and Qwen3-4B reservation benchmark on
M2 Pro with Go 1.27.5. Use the same 15 GiB net budget and five 250 ms
runs per build. Medians measure planner calls only.

| Target context | Parent | Revised | Parent allocations | Revised allocations |
| --- | ---: | ---: | ---: | ---: |
| Fixed 8192 | 4.898 µs | 0.146 µs | 87 | 0 |
| Automatic, 40960 minimum | 74.575 µs | 1.071 µs | 1317 | 0 |

All ten simulated host budgets from 15 through 24 GiB produced the
same target context, draft context, slot count and fit decision.
For each of 336 synthetic layouts the forward planner accepted the
calculated minimum and rejected one byte less. These checks cover
F16 and Q8, sliding windows, embedded drafts, shared and contiguous
KV, and page boundaries.

Run `TestMappedMetalMemoryProfile` with `GOAI_MODEL_MEMORY_ROOT`
set to the local model directory. All 40 matched GGUF cases and four
fixture allocations passed both budget boundaries and the 5% initial
Metal allocation check. The largest observed absolute projection
error was 0.41%. The working-set budget includes reserves beyond the
initial allocation.

Two Mixtral files use the llama tag and routed expert tensors.
The parent profiler attempted to load them as dense models. The
profiler now uses the decoder's family selection, and indexed expert
projections can use Q3_K gate, up or down weights. The Q3_K_M and
Q4_K_M initial allocation errors were 0.18% and 0.17%.

| Tiny Mixtral GGUF | SHA-256 |
| --- | --- |
| Q3_K_M | `c350fee247815a2656d5c6c753cf22512d8dd47c7ece0471e52187f3d5fd9a0a` |
| Q4_K_M | `8652bbba77246fca2a9efed8feb17c0a4d9074649eb92e04add1d1e779713af3` |

For each file run llama-bench b13413 (`b8d32bd4f`), GoAI twice,
then llama-bench again. Use `-ngl 99 -p 0 -n 128 -r 9 -fa 1`.
Time five GoAI passes of 128 single-token Step calls after one warmup
pass with token IDs `1 + (i*917)%1000`. The table gives per-process
median steps/s. The tools use different input IDs, warmup and timing
loops. These are small decoder fixtures with variable timings.

| Format | GoAI 1 | GoAI 2 | llama-bench 1 | llama-bench 2 | Metal vs CPU prefill NRMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q3_K_M | 1356.79 | 1352.15 | 808.91 | 1211.90 | 0.000564 |
| Q4_K_M | 1400.50 | 1403.47 | 1314.52 | 1316.31 | 0.000602 |

The accuracy check compares eight fixed prompt rows against the GoAI
CPU forward pass. A separate initial timing pair with five llama-bench
samples measured 1220.66 versus 1218.31 steps/s for Q3_K_M and
1408.81 versus 1314.04 for Q4_K_M.

### Fitting the target and draft prompt batches together (#1928)

Compared with `cca7ce47e`, retry smaller automatic prompt batches
if even the shortest draft cannot fit alongside the target. Before
widening a partial 256-row calibration result to 512 rows on M2 Pro,
reserve any extra draft workspace. Explicit target and draft limits
remain independent.

Use Go 1.27.5 and the Qwen3-8B and Qwen3-4B profiles identified in
the separate draft experiment above. With one slot and 8192 context
tokens, sweep the net budget from 8000 to 11000 MiB in 1 MiB steps.
Try F16 and Q8 draft KV with the target on F16. For each combination
use both an uncalibrated plan and a synthetic calibration containing
only a 256-row prefill sample. Independently sum the target and draft
minimum budgets using the selected contexts and actual prompt rows.

| Across 12004 cases | Parent | Revised |
| --- | ---: | ---: |
| Plans returned | 9328 | 9688 |
| Plans exceeding the budget | 94 | 0 |
| Maximum excess | 46.63 MiB | 0 |

All 9234 previously valid plans retained their row counts, draft
contexts and combined byte requirements. The revised planner corrected
the 94 over-budget cases and admitted 360 previously rejected cases.

On the M2 Pro, run the same models with `--calibrate off -np 1
-c 8192 --fit-ctx 8192 --fit-target 12065 --spec-type draft-simple
--spec-draft-p-min 0`. The large explicit margin creates a tight
budget without allocating extra memory. The parent refused startup.
With 20.18 GiB available the revised server selected 64 target rows
and a 20-token draft. A five-token prompt generated 32 greedy tokens.
Available host memory varied between launches, so the fixed-budget
sweep supplies the controlled comparison.

Separately, a default Qwen3.8-27B calibration-only launch with
20.22 GiB available and the 3.20 GiB reserve still needed another
1.57 GiB for a 4096-token minimum.

### Calibration scratch and partial pages on M2 Pro (#1928)

Compared with `57009ceb2`, size the temporary decoder's KV pool in
tokens so the final partial page remains available. Apply the same
host reserve as serving and charge the probe's weights, state, KV
and prompt workspace before testing expanded weights.

Use Go 1.27.5, the 19-core M2 Pro and Qwen3.5-9B-Q4_K_M.gguf
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
For a controlled memory test run the real Metal probe with one slot,
4096 context tokens, speculation off, a 20-second budget and a 4096
MiB fit target. Set the supplied host availability to that margin
plus 6015264768 bytes, exactly enough for 64 rows. The machine had
more memory available. The table shows medians of three runs per
build. Excess is the projected working set above the supplied limit.

| Build | Measured prompt rows | Excess bytes | Probe time |
| --- | ---: | ---: | ---: |
| Parent | 256 | 67731456 | 10.386 s |
| Revised | 64 | 0 | 3.305 s |

The smaller measurement fits the planned batch. The difference in
probe time reflects less work during startup. An earlier parent test
with a ten-second deadline did not finish a prompt median.

With `-np 1 -c 4097 --calibrate only --calibrate-budget 6s
--speculative off`, the serving pool holds 4128 tokens in both F16
and Q8. The parent measured the long decode midpoint at 4091 KV
tokens, the revised build at 4092, leaving the intended five steps
through token 4097. Both revised repeats hit their respective caches.

With default settings and `--calibrate only`, parent and revised
calibrations took 18.772 and 18.635 seconds. Both chose 16 slots.
The revised cold plan selected 249312 context tokens and 256 prefill
rows. As memory recovered, three subsequent cached launches returned
identical JSON with 262144 tokens and 512 rows. Their full command
times were 94, 83 and 90 ms including process startup and GGUF open.

### Shared pages and the lookup crossover (#1928)

Compared with `c095071b8`, calibration budgets private KV pages
through the final decode input for every stream in a lookup trial.
The two arms have prefix reuse disabled. If the requests cannot fit
together, a scheduler can serialize them and report a misleading
timing for the requested width. A mixed prompt trial now leaves a
page for the active sequence and shortens its history as needed.

Use TinyLlama Q4_K_M (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`),
Go 1.27.5, the 19-core M2 Pro, `--calibrate only -np 32` and the
built-in code-copy prompt. Its 114 input tokens and 64 outputs need
177 KV positions per request, or six pages. With `-c 512` there are
16 pages. The parent recorded widths 1, 4, 8 and 16 despite room for
only two complete requests. The revised grid measured width 1 and
recovered a 256-row mixed prompt sample at 145.69 ms. Fresh calibration
took 17.55 seconds on the parent and 11.53 seconds on the revised
build. A provisional revised run took 11.55 seconds and was discarded.

With `-c 8192 --calibrate-budget 45s`, the parent stopped at 16
streams in 29.28 seconds. The revised run took 36.52 seconds, including
the new 32-stream pair. All five widths matched ordinary output IDs.
The table reports time after the first token in milliseconds.

| Streams | Ordinary | Adaptive | Proposed tokens |
| ---: | ---: | ---: | ---: |
| 1 | 331.0 | 68.5 | 57 |
| 4 | 497.8 | 191.4 | 214 |
| 8 | 803.7 | 584.9 | 349 |
| 16 | 1693.1 | 1487.3 | 549 |
| 32 | 3516.6 | 3340.6 | 862 |

The cached plan paused lookup at 33 active requests, keeping the
last measured win enabled. A repeat calibration-only process loaded
the record in 51 ms including process startup and opening the model.

For the HTTP comparison submit the same 114 input IDs simultaneously
to `/v1/completions`, with 64 greedy outputs per request. Keep 32 slots,
8192 shared KV tokens, 2048 tokens per slot and prompt caching off.
Use the cached GoAI plans above. Compare llama-server b13413
(`b8d32bd4f`) with full Metal offload, flash attention and either
`--spec-type none` or `--spec-type ngram-simple`. For each client
count, run ngram-simple, parent, revised, none, then reverse order.
Repeat with a four-output warmup before each wave. Report mean
aggregate output tokens/s across two processes per configuration,
including prompt processing. All 768 measured responses returned
the same text and reported zero cached tokens.

| Clients | Warmup | Parent | Revised | llama-server none | llama-server ngram-simple |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | No | 420.07 | 440.32 | 506.34 | 721.37 |
| 32 | No | 476.11 | 479.26 | 565.51 | 735.67 |
| 16 | Yes | 477.94 | 504.96 | 509.70 | 728.32 |
| 32 | Yes | 513.99 | 518.59 | 568.04 | 741.53 |

Cold GoAI timings varied substantially. Warm throughput improved
5.7% at 16 clients and 0.9% at 32 in this small sample. Both
llama-server configurations remained faster on this copy workload.

### Aligning dense mixed steps with cached projections (#1928)

Compared with `f7d3bd770`, count active decode rows inside a full
Metal projection tile. A 256-row prompt limit with three ready
decodes now permits 253 prompt rows. This lets the combined forward
reuse cached row-major weight expansions. Apply the policy only to
eligible mapped dense projections with expansion caching enabled
and no adapters. Keep at least seven eighths of the prompt allowance.
If the longest pending prompt fits only at the original limit, keep
that limit. The verification row count and FIFO order are unchanged.

Use Go 1.27.5, the 19-core M2 Pro and the preceding TinyLlama Q4_K_M
checkpoint. Use the same 114 input IDs, 64 greedy outputs, 32 slots,
8192 shared KV tokens, 2048 per slot and disabled prompt reuse.
GoAI used a cached 45-second calibration with 512 standalone and
256 mixed prompt rows and a lookup threshold of 33. Use llama-server
b13414 (`ce8635e3e`) with full Metal offload and flash attention.
Warm each process with four generated tokens and send the measured
wave simultaneously over streaming HTTP. Run ngram-simple, parent,
revised, none, then reverse order. Report the two-run mean output
rate including prompt processing and the mean of per-run median
times to first nonempty text. All 384 responses matched with zero
prompt tokens reused.

| Server | 16 clients tok/s | 16 clients first text (ms) | 32 clients tok/s | 32 clients first text (ms) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 513.77 | 1039.51 | 521.62 | 1796.57 |
| Revised | 641.79 | 701.72 | 669.51 | 1163.92 |
| llama-server none | 498.11 | 839.42 | 550.94 | 978.94 |
| llama-server ngram-simple | 714.63 | 930.22 | 728.39 | 1008.56 |

For a second 32-client test, vary the input length from 96 to 127
tokens. For zero-based request i and position j, send token
`1000 + (937*i + 71*j) % 13000`. Ignore EOS and generate 64 tokens.
Run parent, revised, revised, parent. No draft tokens were accepted.
Throughput rose from 519.13 to 660.42 tokens/s, and median first text
fell from 1935.85 to 1271.80 ms. All output hashes matched their
corresponding parent requests. These tests cover short prompts on
a model whose expanded weights fit in the cache.

### Partial tiles in cached Metal projections (#1928)

Compared with `0a94b857a`, the M2 Pro batch path for Q4_K and Q6_K
now sends the complete 64-row tiles of a 257–511 row projection to
the cached row-major MPS product. The remaining 1–63 rows use the
direct quantized kernel. The split requires an available cache entry
and permission to use half precision. Below 257 rows, splitting or
padding slowed several measured shapes. A separate dense kernel for
the cached expansion also regressed short batches and was discarded.

For each of the 252 affected row counts and both weight formats,
compare 256-input, 512-output projections to the CPU reference on
the first and second pass. All 504 cases passed with normalized RMS
error at most 0.001 per tile, including the final partial tile. The
output guard remained intact and the expansion was reused. On a
warm 420-row projection with 2048 inputs and 32000 Q6_K outputs,
median GPU time fell from 18.91 to 10.19 ms over five passes with
four projections per pass.

Use Go 1.27.5, TinyLlama Q4_K_M (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`)
and the preceding 32-slot server settings. Use a single client.
GoAI retained 1814036480 bytes of expanded weights in both builds.
Compare macOS arm64 llama-server b13415 (`77a37b367`) with lookup
off and with ngram-simple. Run parent, revised, none, ngram-simple,
then reverse order. Warm each process with 513 input and four output
tokens. For each of four passes, prepend token IDs
`1000 + (71*j + 937*i) % 13000` to the 114-token copy prompt to
reach the desired length. Start j at zero, vary i from 1 to 4, and
reverse length order on alternate passes. Request 16 greedy outputs.
All 384 responses matched the corresponding parent text, with zero
prompt tokens reused.

Median milliseconds to first nonempty streamed text over eight
requests per length and server follow. GoAI reserves the final input
token for sampling, so lengths one above a multiple of 64 are
unchanged controls.

| Input tokens | Parent | Revised | llama-server none | llama-server ngram-simple |
| ---: | ---: | ---: | ---: | ---: |
| 257 | 115.37 | 115.10 | 133.93 | 135.55 |
| 258 | 184.71 | 122.96 | 133.98 | 135.43 |
| 289 | 186.18 | 133.44 | 147.40 | 148.58 |
| 320 | 187.12 | 145.98 | 147.78 | 149.28 |
| 321 | 140.56 | 139.92 | 160.60 | 162.05 |
| 353 | 212.35 | 157.44 | 174.83 | 176.44 |
| 385 | 163.90 | 163.99 | 189.97 | 191.46 |
| 421 | 241.64 | 185.27 | 202.86 | 204.03 |
| 449 | 189.23 | 189.23 | 217.51 | 219.24 |
| 480 | 269.19 | 208.08 | 217.21 | 219.02 |
| 512 | 270.19 | 220.21 | 232.19 | 233.96 |
| 513 | 213.38 | 213.35 | 238.43 | 240.22 |

Across all lengths the median time to last text was 216.03 ms on
the parent, 190.17 ms revised, 271.31 ms with llama-server none
and 214.57 ms with ngram-simple. This test measures one client
and leaves the concurrent copy comparison open.

### Leading decode rows in the last dense layer (#1928)

Compared with `dbb95ed78`, mixed dense Metal steps write KV for
every input but run the final output projection and feed-forward
network only for the leading decode rows. Paged F16 and Q8 also
limit the final attention reduction to those rows. Sparse selections
and full hidden-state captures keep the full dense computation.

On the 19-core M2 Pro with Go 1.27.5, time one mixed step with
independent single-token decode sequences and one prompt filling
the remaining rows. Use TinyLlama Q4_K_M (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`),
33 slots, 1024 context per slot, 8192 shared F16 tokens and expanded
weight caching. Report the mean of two process medians, each with
one warmup and four timed steps. Timings include producing logits.

| Decode rows | Total rows | Parent ms | Revised ms |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 19.19 | 19.09 |
| 8 | 32 | 19.58 | 18.99 |
| 16 | 32 | 19.49 | 19.32 |
| 1 | 256 | 112.74 | 109.06 |
| 8 | 256 | 112.85 | 109.11 |
| 16 | 256 | 113.42 | 109.46 |
| 32 | 256 | 113.75 | 110.12 |
| 8 | 420 | 186.42 | 179.55 |
| 16 | 512 | 216.43 | 208.52 |

For Qwen3-4B-Instruct-2507 Q4_K_M (SHA-256
`3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`),
use 8192 context per slot, 12288 shared tokens and no expansion
cache. Position the prompt at 7168 with AdvanceUncomputed for a
synthetic long-context timing. At 16 decode rows and 512 total rows,
one process median fell from 1610.27 to 1569.93 ms. Keeping all
attention reductions while reducing only projections took 1593.05 ms.
Across both models all checked greedy choices matched. The changed
matrix shapes produced current-step logit NRMSE up to 0.001081.
After feeding the same next token, all logits matched bit for bit,
including those for the appended prompt.

Repeat the preceding 114-input, 64-output streaming copy comparison
with llama-server b13415 (`77a37b367`). Keep 32 slots, 8192 shared
tokens, 2048 per slot, no prompt reuse and the four-output warmup.
Run ngram-simple, parent, revised, none and then reverse order.
All 384 responses matched. Mean output tokens/s follow.

| Clients | Parent | Revised | llama-server none | llama-server ngram-simple |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 625.07 | 637.61 | 484.00 | 714.00 |
| 32 | 661.82 | 677.60 | 550.27 | 727.46 |

The two runs per build overlap in throughput. In the 32-client
varied-prompt control from the cached projection test, throughput
rose from 656.82 to 675.23 tokens/s with matching text in all 128
responses. The ngram-simple copy comparison remains open.

### Final paged attention in Qwen3.5 mixed steps (#1928)

Mixed steps place decode tokens before prompt chunks. In the last
attention block, write all keys and values but compute attention,
the head gate and the output projection only for the leading rows
that need logits. Noncontiguous selections still use the full batch.
DeltaNet layers update the recurrent state of every row.

On an M2 Pro with 32 GiB and Go 1.27.5, compare 3a2908a67 with this
change using Qwen3.5-9B Q4_K_M, 17 slots, a 34,816-token context
and a 40,960-token paged pool. Use fresh sequences, advance each
decode sequence by 256 positions and the prompt sequence by the
prefix length with `AdvanceUncomputed`. Time one greedy mixed step,
including the token readback. Run parent, revised, revised, parent.
Each cell gives the mean of two seven-step medians in milliseconds
after one warmup per shape, parent → revised.

| Decode rows | Appended tokens | 512 prefix | 7,168 prefix | 32,768 prefix |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 31 | 105.02 → 105.08 | 123.10 → 120.97 | 196.84 → 185.35 |
| 4 | 28 | 107.32 → 106.82 | 126.53 → 123.17 | 202.19 → 189.93 |
| 8 | 24 | 109.18 → 108.77 | 128.25 → 125.38 | 203.64 → 191.18 |
| 16 | 32 | 158.94 → 158.51 | 177.83 → 174.42 | 260.15 → 246.66 |

The synthetic prefixes isolate the cost of reading long histories.
At 32,768 positions the step takes 5.2–6.1% less time. At 512 the
difference stays below 0.5%. These timings exclude prompt ingestion
and server scheduling.

For correctness, prefill 32 real token IDs per sequence, run four
mixed steps and then four teacher-forced decodes across all sequences.
Across nine shapes with 1–16 decode rows, all 756 greedy picks matched
both the parent and separate prefill plus decode. The logits differed
in eight shapes. The maximum row-wise relative L2 error against the
parent was 0.000131. The corresponding maximum against the separate
execution was 0.001527 for both builds.

### Reading gated queries during head normalization (#1928)

Qwen3.5 stores each query next to its gate. Metal now normalizes the
query directly into the contiguous query buffer while normalizing keys
in place. The gate stays available for attention output. For 256-wide
heads, each lane retains its input across the reduction. Keep the
runtime threadgroup width in the reduction. Substituting a constant
changed the result against the separate RMSNorm reference.

On M2 Pro with Go 1.27.5, compare an explicit strided copy followed
by QK normalization with the fused operation in the same build. Use
16 query and four key heads, 256 channels per head and a barrier
between dependent operations. Alternate order, discard two warmups,
time 11 command buffers per path and divide wall time through Finish
by min(128, 8192 / rows) repetitions. Values are the mean of the
two process medians in microseconds per operation.

| Rows | Copy and normalize | Fused |
| ---: | ---: | ---: |
| 1 | 50.28 | 7.20 |
| 16 | 20.78 | 16.02 |
| 17 | 14.66 | 11.88 |
| 128 | 47.71 | 40.42 |
| 512 | 186.93 | 143.53 |

Compare the full decoder against `1357f79c5` on Qwen3.5-9B Q4_K_M
with 64 slots, 512 positions per sequence and an 8192-token pool.
Start each sequence with four prompt tokens, warm up four greedy
steps and time 16 more. Run revised, parent, parent, revised and
then reverse the build order. The median tokens/s across four
processes per build changed by less than 0.4% at each width.

| Streams | Parent | Revised |
| ---: | ---: | ---: |
| 1 | 32.12 | 32.23 |
| 8 | 166.97 | 167.30 |
| 16 | 224.72 | 225.37 |
| 17 | 182.04 | 181.92 |
| 24 | 244.85 | 245.46 |

All generated token IDs and final float32 logits matched bit for bit
at every width. All logits were finite. The isolated operation saves
time, but full-model variation is comparable to the throughput change.
The seventeenth stream still reduces aggregate throughput.

### One trailing row at nine and seventeen streams (#1928)

On the M2 Pro, the ninth and seventeenth tokens each opened an
eight-row matrix tile with seven empty rows. Pack the last token in
the order of the weight fragment and accumulate its dot product in
the four lanes that own each output. This reuses the weights already
decoded for the full tiles. The path applies to mapped Q4_K and Q6_K
and the single-SIMD-group Q5_K grid. Each pipeline cache distinguishes
the tail from ordinary tiles of the same width.

Compare with `ed99cfc36` on a 19-core M2 Pro, Go 1.27.5, Qwen3.5-9B
Q4_K_M (SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 64 slots, 512 positions per sequence and 8192 shared KV tokens.
For sequence i prefill four IDs 1 + (13j + 11i) % 1024, starting
at j = 0. Start decode with 130 + i. Warm up four greedy steps and
time the next 16. Run revised, parent, parent, revised and then swap
the build order. The table gives median aggregate output tokens/s
over four processes per build.

| Streams | Parent | Revised | Change |
| ---: | ---: | ---: | ---: |
| 8 | 167.29 | 167.52 | +0.13% |
| 9 | 134.55 | 160.59 | +19.35% |
| 16 | 224.90 | 224.97 | +0.03% |
| 17 | 181.84 | 213.27 | +17.29% |
| 18 | 191.63 | 191.41 | −0.12% |
| 24 | 245.42 | 245.41 | <0.01% |

All 1,840 generated IDs per process matched. All final logits were
finite. The final row uses a different summation order. Its relative
L2 error against the parent logits was 0.000657 at nine streams and
0.000381 at seventeen. Other rows matched bit for bit. Projection
tests compare the changed row with a float64 dot product of the
rounded half operands (relative L2 below 0.000001), retain exact
checks for full tiles and verify guard rows and byte selection.

Fresh calibration with `--calibrate=only` took 18.613 s. It measured
73.516 ms at 16 streams and 82.511 ms at 17 with 512 KV tokens per
stream. The seventeenth stream still reduces throughput, so the
automatic plan kept 16 slots. These isolated improvements do not
establish the 64-client server target.

### Sharing activation pairs at the start of a tile (#1928)

Compared with `fb0856b2c`, pack the four distinct column pairs of a
trailing token once per 32-channel band. All eight output rows read
the same four vectors. Two trailing tokens use eight vectors. Keep
the normal matrix tile for narrow two-row cases and for 18-row Q6_K
projections with more than 4096 input channels. In an exploratory
4096 × 12288 Q6_K projection the two-row variant took 572 µs versus
564 µs with the matrix tile. The Q5_K path requires the wide grid.

Repeat the preceding M2 Pro Qwen3.5-9B Q4_K_M greedy protocol with
Go 1.27.5. Run parent, revised, revised, parent and then reverse
the build order. Each cell gives median aggregate output tokens/s
over four processes per build.

| Streams | Parent | Revised | Change |
| ---: | ---: | ---: | ---: |
| 9 | 160.41 | 170.67 | +6.40% |
| 10 | 148.18 | 164.78 | +11.20% |
| 16 | 224.00 | 224.38 | +0.17% |
| 17 | 212.64 | 212.37 | −0.12% |
| 18 | 190.77 | 201.70 | +5.73% |
| 24 | 245.24 | 245.56 | +0.13% |

All 1880 generated IDs per process matched and all logits were finite.
Only the last two rows at 10 and 18 streams changed summation order.
Final logits for every other row matched bit for bit. Maximum relative
L2 error against the parent on the changed rows was 0.000657. The
projection tests cover ragged output sizes, alternating tile shapes,
independent projections and float64 reference products.

With `--calibrate=only -ub 10`, fresh calibration took 10.77 s and
selected nine slots. The measured steps at eight, nine and ten streams
were 49.116, 54.391 and 62.133 ms. With `-ub 18`, calibration took
14.06 s and selected 16 slots. Steps at 16, 17 and 18 streams were
73.585, 82.715 and 92.283 ms. The throughput drop at the seventeenth
stream still prevents a higher automatic limit on this checkpoint.

### Dense activation storage for two full tiles and a tail (#1928)

Compared with `b205e99a3`, store the one or two trailing tokens before
the two complete eight-row tiles. Each 32-channel band of the tail
uses four vectors per token. The full tiles now read contiguous bands.
Keep the adjacent layout for a single full tile. Moving the tail to
the front at nine rows slowed several large projections by 2–5%.

On M2 Pro with Go 1.27.5, start a fresh process for each width and
build. Upload a Q4_K matrix with 4096 outputs and 12288 inputs, disable
expanded weight caching and run two eight-row projections. Measure
the change in Metal currentAllocatedSize while recording a projection
at the requested width, before committing the command buffer. The
first 17-row recording grew by 576 KiB on the parent and 416 KiB on
the revision. At 18 rows the figures were 576 and 432 KiB. Repeating
each width needed no new allocation. A previously retained larger
buffer can mask this saving in a running server.

Repeat the preceding Qwen3.5-9B Q4_K_M greedy protocol in two blocks,
parent, revised, revised, parent and the reverse build order. Median
aggregate output tokens/s across four processes per build follow.

| Streams | Parent | Revised |
| ---: | ---: | ---: |
| 9 | 170.44 | 170.02 |
| 10 | 164.47 | 164.75 |
| 16 | 225.22 | 224.94 |
| 17 | 212.21 | 212.99 |
| 18 | 201.45 | 203.94 |
| 24 | 245.37 | 245.49 |

All 1880 generated IDs per process, all final float32 logits and 78
projection hashes matched the parent at the same width. Changing from
17 to nine rows can change Q5_K rounding on both builds. The isolation
test zeros the two full tiles at the original width and checks the
tail exactly, alongside the float64 reference checks. The measured
17-stream rate still falls short of the 16-stream rate.

### Explicit ngram-simple lookup on M2 Pro (#1877)

Compare `1f3558ed0` and the revised server built with Go 1.27.5 with
llama-server b13417 (`da7482f88`, macOS arm64). Use the 114-token
TinyLlama Q4_K_M code-copy prompt above, 64 greedy streamed outputs,
four slots, 8192 unified context tokens, and prompt caching disabled.
Set `--spec-type ngram-simple` on both servers. Disable calibration on
GoAI. Use full offload, flash attention and a 2048-token per-slot
cap on llama-server. Run one warmup and five timed bursts at each
client count per process. Run the parent, revised, llama-server,
llama-server with N=4 and M=8, and revised with N=4 and M=8, then
reverse the order after the high-threshold control.

| Server | Suffix N | Draft M | 1 client, tok/s | 4 clients, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Parent, native lookup | variable | 24 | 377.92 | 515.73 |
| Revised | 12 | 48 | 410.76 | 520.56 |
| llama-server | 12 | 48 | 456.67 | 671.28 |
| Revised | 4 | 8 | 374.04 | 496.39 |
| llama-server | 4 | 8 | 343.95 | 455.72 |

Values are median aggregate output tokens/s across ten bursts.
With N=4 and M=8, raising the GoAI hit count to 99 prevented drafting
and yielded 150.83 and 309.88 tokens/s over five bursts. All 275
timed responses matched. The revised server wins at the smaller
explicit sizes. The default comparison still favors llama-server.
GoAI reserves one of the 48 verification rows for the sampled token,
so it can verify at most 47 guesses at once.

### Narrow key and value projections at 65–127 prompt rows (#1928)

Compared with `943aa6ad1`, M2 Pro Q4_K and Q6_K projections with
128–511 outputs and at least 2048 inputs use the direct matrix kernel
when the batch permits half operands. Previously they fell back to
one thread per output after 64 rows. Across the same 65–127 row range,
an odd number of eight-row tiles now needs only two packs, including
for wider projections. Full-precision requests retain their old path.

On the 19-core M2 Pro with Go 1.27.5, use four slots, 2048 positions
per sequence, 8192 shared KV tokens and no expanded weight cache.
Start fresh sequences with input IDs 1 + (53j % 2048), starting at
j = 0. Time prefill of all but the final ID and one greedy decode.
Run parent, revised, revised, parent. For 114 input tokens the mean
of two five-run medians after one warmup per shape was as follows.

| Q4_K_M model | Parent ms | Revised ms | Reduction |
| --- | ---: | ---: | ---: |
| TinyLlama 1.1B | 103.18 | 63.06 | 38.9% |
| Llama 3.2 3B Instruct | 181.29 | 165.63 | 8.6% |
| Qwen3 4B Instruct 2507 | 235.33 | 218.20 | 7.3% |

TinyLlama uses 256-output KV projections. The other models use 1024
outputs and benefit from fewer packs. For a separate numerical check,
prefill N − 1 IDs 1 + ((53j + 71N) % 13000) at N = 66, 72, 80, 82,
96, 98, 112, 114, 120 and 128. Read the logits for four teacher-forced
tokens 130 + 7i starting at i = 0. All 120 greedy picks matched.
Llama 3.2 and Qwen3 logits matched exactly. TinyLlama's maximum relative
L2 error was 0.000995 or less. The projection tests check 378 cases
against the CPU with exactly representable inputs and guard rows.

Checkpoint SHA-256 values follow.

- TinyLlama 1.1B `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`
- Llama 3.2 3B `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`
- Qwen3 4B `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`

Repeat the preceding 114-token TinyLlama HTTP copy test with default
`--spec-type ngram-simple` sizes. Run parent, revised, llama-server
b13417 (`da7482f88`) and then reverse order. The table shows median
aggregate tokens/s over ten bursts and median time to first nonempty
text in milliseconds over individual requests.

| Server | 1 client tok/s | First text ms | 4 clients tok/s | First text ms |
| --- | ---: | ---: | ---: | ---: |
| Parent | 414.06 | 104.90 | 519.37 | 337.99 |
| Revised | 561.97 | 64.42 | 562.05 | 306.42 |
| llama-server | 480.20 | 66.59 | 670.28 | 214.97 |

All 150 responses matched. GoAI led at one client. The four-client
comparison still favors llama-server.

### Mixed prompt scheduling for dense Llama on M2 Pro (#1928)

Compared with `62adf4c16`, include active decode rows in the alignment
of mapped dense Llama batches even without an expanded weight cache.
Use 16-row alignment for short mixed batches. Keep at least seven
eighths of the prompt allowance and avoid splitting the longest prompt
when it would otherwise finish in this step.

With calibration disabled, a paged Q4_K Llama with a wide gate can
use 112 rows when the scratch, context and stall limits permit it.
Budget one estimated decode step per eight-row tile with all other
slots active at the reference context. Reserve half the stall budget
for other work. Fourteen tiles are the last even count below the
128-row expansion crossover. In an exploratory four-client sweep
with one active decode, 63, 95, 111, 127, 191, 255 and 383 prompt rows
gave 657, 655, 690, 605, 638, 672 and 643 tokens/s respectively.
The final change leaves the Metal kernels unchanged.

Repeat the preceding TinyLlama Q4_K_M copy test on M2 Pro with
Go 1.27.5, 114 input IDs, 64 greedy streamed outputs, four slots,
8192 shared KV tokens, disabled prompt reuse, `ngram-simple` and
`--calibrate off` on GoAI. Compare with llama-server b13418
(`b06819177`, macOS arm64). Start llama-server, revised and parent,
then reverse order. After one warmup, measure seven bursts per client
count per process. Report median aggregate output tokens/s across
14 bursts and median time to first nonempty text across requests.

| Server | 1 client tok/s | First text ms | 4 clients tok/s | First text ms |
| --- | ---: | ---: | ---: | ---: |
| Parent | 556.80 | 65.15 | 563.70 | 300.75 |
| Revised | 557.41 | 64.97 | 675.67 | 247.88 |
| llama-server | 479.12 | 66.62 | 670.48 | 214.96 |

All 210 responses matched. The four-client throughput difference
against llama-server is under 1%. Its first text still arrived sooner.
With forced calibration, both GoAI plans selected 256 mixed prompt
rows. One process per build measured 627.86 and 655.91 tokens/s over
five four-client bursts, respectively. The revised calibration was
provisional. All 40 responses matched.

For a separate control, use four prompts with lengths 96 + 9i and
IDs 1000 + (937i + 71j) % 13000 for client i and position j, both
zero-based. Ignore EOS and run parent, revised, revised, parent with
five bursts per process. All 80 responses matched by client. Throughput
rose from 321.06 to 353.97 tokens/s and median first text fell from
294.35 to 217.01 ms. The longest gap between nonempty text chunks
increased from 23.85 to 57.09 ms.

### Finishing short prompt remainders during decode (#1928)

Compared with `34891d02a`, if a mixed step exhausts its prompt budget
and the last prompt has at most one eighth of its just-processed rows
left before sampling, start the next pass with that remainder. Keep
the previous rotation for longer remainders and checkpointed batches.
This lets another prompt use the rest of the same pass. For uncached
mapped dense Llama on M2 Pro, include the sampling row in a lone
greedy prefill below 128 rows if it fits the last eight-row tile.
Keep the separate draft model on its original schedule.

Repeat the preceding four-slot TinyLlama Q4_K_M copy benchmark on
M2 Pro, Go 1.27.5, with calibration and prompt reuse disabled and
`--spec-type ngram-simple`. Run llama-server b13418 (`b06819177`),
revised, parent and then reverse order. Time seven bursts per process
after warmup. Each response has 114 input and 64 output tokens.

| Server | 1 client tok/s | Median first text ms | 4 clients tok/s | Median first text ms |
| --- | ---: | ---: | ---: | ---: |
| Parent | 558.64 | 64.71 | 675.02 | 247.81 |
| Revised | 571.19 | 61.60 | 670.59 | 219.43 |
| llama-server | 479.51 | 66.56 | 669.39 | 214.99 |

All 210 responses matched. The revised four-client median first text
fell 11.5% at a cost of 0.66% aggregate throughput. The difference
in throughput from llama-server was under 0.2%. With eight slots,
16384 shared KV tokens and eight clients, ten bursts per build gave
453.49 → 351.61 ms median first text and 692.82 → 689.44 tokens/s.
The slowest first text increased from 475.45 to 491.52 ms. All 240
responses across four and eight clients in that sweep matched.

The preceding four-client varied-prompt control gave 223.69 → 214.48 ms
median first text and 354.43 → 356.94 tokens/s. All 80 responses
matched by client. On TinyLlama and Llama 3.2 3B Instruct Q4_K_M,
compare full prefill with a separate final decode for lengths 2–127
excluding one above a multiple of eight. For length N use IDs
1 + ((53j + 71N) % 13000) from j = 0. All 222 greedy picks and the
next picks after feeding ID 5 matched across the two paths.

### Selecting dense prompt outputs before the final feed-forward layer (#1928)

Compared with `3098ed8fc`, gather the attention outputs and residuals
for completed prompts before the last output and feed-forward projections.
Attention still sees the full batch and all tokens update KV. The path
requires an uncached mapped dense Llama tile policy, at least 32 input
rows and at most one selected row per eight inputs. Use whole eight-row
tiles below 128 rows. At 192, 256, 320, 384 and 448 rows, retain 128
projection rows for the row-major product. Leave other large widths
unchanged. Hidden-state capture and adapter paths keep the full batch.

An initial version reduced directly to the selected count. It changed
one greedy pick at 256 rows on Llama 3.2 3B. Keeping eight rows still
changed that pick. Keeping 128 rows fixed it. At 512 rows the shorter
projection also changed rounding, so this width stays on its original
path. Compare the final policy with full projection at 25 widths
from 32 to 512, using one and four sequences on each of TinyLlama
1.1B and Llama 3.2 3B Instruct Q4_K_M. For total width N use IDs
1 + ((53j + 937i + 71N) % 13000) at sequence i, position j. Split
rows evenly with the remainder on the last sequence. All 250 output
rows had zero relative L2 error. Tests also cover scattered selections
and subsequent cache reads with contiguous, paged F16 and paged Q8 KV.

Repeat the preceding M2 Pro TinyLlama HTTP test with Go 1.27.5 and
llama-server b13418 (`b06819177`). Use the same 114-token input,
64 streamed outputs, four slots, no prompt reuse, calibration off
and `ngram-simple`. Run llama-server, revised, parent, then reverse
order. After warmup, time seven bursts per client count per process.

| Server | 1 client tok/s | Median first text ms | 4 clients tok/s | Median first text ms |
| --- | ---: | ---: | ---: | ---: |
| Parent | 571.72 | 61.86 | 671.25 | 218.64 |
| Revised | 582.26 | 60.00 | 673.83 | 217.49 |
| llama-server | 479.51 | 66.61 | 671.40 | 214.49 |

All 210 timed responses matched. The four-client rates differ by
less than 0.4%, with llama-server returning first text 3 ms sooner.

For the isolated prefill check, run revised, parent, parent, revised
with four slots and the same KV limits. Discard a full sweep in each
process, then take the median of five passes after one warmup at each
width. Mean time across the two medians fell from 60.81 to 59.00 ms
at 114 tokens and from 128.77 to 126.91 ms at 256 tokens for one
sequence. Controls at 8, 16, 24 and 512 rows stayed within 0.5%.

### Ordering the extra dot products at 17 and 18 streams (#1928)

Compared with `ca43602da`, the M2 Pro Q4_K and Q6_K projection
starts its trailing dot products before the two full matrix tiles.
One full tile keeps the previous order. The matrix loops initialize,
accumulate and store only matrix tiles. A separate trial expanding
the shared tail to float32 slowed the 17-row projections, and
reassociating the dot products changed output hashes.

Use Go 1.27.5 on the 19-core M2 Pro with Qwen3.5-9B Q4_K_M
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use 64 slots, 512 positions per sequence and 8192 shared KV tokens.
Prefill four IDs 1 + ((13j + 11i) % 1024) for position j of sequence
i starting at zero. Start with ID 130 + i. Warm up four greedy steps
and time 16. Run parent, revised, revised, parent and then reverse
the build order. Median aggregate output tokens/s follow.

| Streams | Parent | Revised | Change |
| ---: | ---: | ---: | ---: |
| 9 | 170.64 | 170.32 | −0.19% |
| 10 | 164.48 | 164.27 | −0.13% |
| 16 | 225.22 | 225.36 | +0.06% |
| 17 | 213.09 | 216.77 | +1.73% |
| 18 | 204.66 | 210.60 | +2.90% |
| 24 | 245.49 | 245.55 | +0.02% |

All 1880 generated IDs per process and the final finite float32 logits
matched bit for bit. So did 317 width checks, 78 projection cases and
three vocabulary projection checks. For the 248320 × 4096 Q6_K head,
take the median GPU time of nine passes after warmup and average
two process medians per build in opposite orders. At 17 rows the
projection fell from 8468 to 8159 µs. At 18 it fell from 8926 to
8714 µs. The 16-row control changed by less than 0.1%.

Fresh calibration took 18.549 s and retained 16 slots. With 512 KV
tokens per stream, 16 streams took 73.688 ms per step and 17 took
81.883 ms. The seventeenth stream still reduces aggregate throughput.

### Single-stream sampling with history penalties (#1928)

Compared with `9d7cb8923`, a single eligible Metal row can apply
repetition, frequency and presence penalties while selecting top-k
directly from shared memory. The scheduler reuses token counts and
clears the entries touched by the current history window. On ARM64,
skip a 16-logit block only if every count is zero and every input is
strictly below the float32 representation of the float64 heap cutoff.
A rounded-up cutoff, a later boosted token, a NaN and a scalar tail
are covered by the block-scan test. Ambiguous top-k boundaries return
to the existing sampler before consuming a random draw.

On the M2 Pro with Go 1.27.5, time 300 ms per draw benchmark in each
of two opposite-order process pairs. Use the synthetic row from
`BenchmarkMetalSingleRowPenalties`, 64 history IDs, top-k 40, top-p
0.95, min-p 0.05, temperature 0.8 applied last, top-n-sigma −1,
repeat penalty 1.1 and frequency penalty 0.25. On the parent include
the host download and reference draw when the shortlist is unavailable.
Mean microseconds per draw across processes follow.

| Vocabulary | Parent | Revised | Parent without penalties | Revised without penalties |
| ---: | ---: | ---: | ---: | ---: |
| 32000 | 94.11 | 17.57 | 13.65 | 13.54 |
| 151936 | 426.53 | 32.10 | 23.06 | 22.55 |
| 248320 | 682.31 | 44.40 | 28.60 | 28.26 |

For streaming HTTP use four slots, 8192 unified context tokens and
one client. Disable prompt reuse, speculation and GoAI calibration.
Use llama-server b13418 (`b06819177`, macOS arm64) with full offload
and flash attention. Keep the filters above, add presence penalty 0.1
and set the penalty window to 64. Use the following 21-token prompt
with a newline and four spaces after the comment.

```python
def merge_sorted(a, b):
    # Merge two sorted Python lists in ascending order.
```

Run llama-server, parent, revised and then reverse order. After one
warmup per process, use seeds starting at 123. For Qwen3.5-2B Q4_K_M
request 96 outputs for five seeds. For Qwen3.5-9B Q4_K_M request 64
for three seeds. Median output tokens/s including prompt time follow.

| Model | Parent | Revised | llama-server |
| --- | ---: | ---: | ---: |
| 2B, all seeds | 97.60 | 103.54 | 85.93 |
| 2B, seeds 124–127 | 97.69 | 103.62 | 85.52 |
| 9B, all seeds | 29.67 | 30.78 | 26.61 |

All 16 paired GoAI replies matched by seed. The two engines generated
different text. At seed 123 on 2B both GoAI builds stopped at 49
tokens while llama-server reached 96. All other runs reached the cap.

### Concurrent history penalties on Metal (#1928)

Compared with `6f20f6d41` on M2 Pro, Go 1.27.5. Run
`BenchmarkMetalBatchSampling` with the added penalty cases on both builds
at 300 ms per case in parent, revised, revised, parent order. At 151936
scores per row, mean time for a penalized batch fell from 1.667 to
0.161 ms for four rows and from 6.755 to 0.706 ms for 16 rows.
One row took 32.7 and 33.0 µs respectively. One history table serves
all rows. Each row retains only its candidates until every cutoff passes.

Repeat the streaming test above on Qwen3.5-2B Q4_K_M with 16 slots,
8192 context tokens, seeds starting at 124 per burst and a 48-token cap.
Run parent, llama-server b13418, revised and then reverse order.
For each client count per process, warm up once and time three bursts.
Report the median of six aggregate output rates, including prompt time.

| Clients | Parent tok/s | Revised tok/s | llama-server tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 102.10 | 101.73 | 81.52 |
| 4 | 216.57 | 253.55 | 159.48 |
| 16 | 375.99 | 483.68 | 281.13 |

Both GoAI builds produced the same per-seed text hash counts. At 16
clients one seed produced two variants across bursts on each build.
Each GoAI burst at 16 clients included one 29-token completion. All
other responses reached 48 tokens, including all llama-server responses.
The engines sampled different text. These fixed-slot results leave the
automatic stream selection target open.

### Online sampled decode timing (#1928)

At `d9d2f08ec`, online observations stopped at the return from
`Logits`. That omitted token selection and counted steps even when
downloading logits subsequently failed. Time ordinary sampled steps
through emission while keeping the KV count from before decode.

On M2 Pro with Go 1.27.5, use Qwen3.5-2B Q4_K_M with 16 sequences,
512 positions per sequence and an 8192-token pool. Start sequence i
at token 130+i with seed 124+i. Use the penalty settings above with
speculation off. Repeat with a −1 logit bias on token 8 to exercise
host selection. Run parent, revised, revised, parent. For each path
discard four warmups and compare the observation to a clock around
`batchIteration.execute` over 40 steps per process. Token hashes
matched across builds. Medians in milliseconds follow.

| Selection | Parent observed | Parent elapsed | Revised observed | Revised elapsed |
| --- | ---: | ---: | ---: | ---: |
| Resident top-k | 24.699 | 25.375 | 25.489 | 25.489 |
| Host with bias | 24.650 | 34.616 | 34.769 | 34.770 |

Replay the first 32 observations per process into online admission
with a flat 25 ms initial cost, a 30 tokens/s floor and 1% minimum
gain. At 15 streams of 31 tokens plus a 31-token prompt, the parent
admitted the biased sixteenth stream in both runs. The revised
observations of 35.10 and 34.58 ms held it back in both runs.
Resident draws passed on both builds. This isolates the speed floor
with a controlled initial cost. The default profile uses a lower floor.

### Sparse logit bias in resident Metal sampling (#1928)

Repeat the online sampled decode test above on the M2 Pro with
Go 1.27.5. Parent `649b5bb16` has the same tree as `8e591a2a6`.
Sort up to 1024 bias IDs per row and stop the SIMD skip loop before
each affected block. Apply each bias in float64 before repetition,
frequency and presence penalties. Hard masks replace the score with
negative infinity. Larger bias maps retain the general sampling path.

| Qwen3.5-2B Q4_K_M, 16 streams | Parent median ms | Revised median ms |
| --- | ---: | ---: |
| History penalties | 25.505 | 25.433 |
| History penalties and −1 on token 8 | 34.617 | 25.538 |

All four processes matched generated token hashes for each setting.
The biased case completed steps 26.2% faster by elapsed time. The
30 tokens/s replay held back stream 16 on both parent runs and admitted
it on both revised runs. The unbiased case passed on three of four
runs. Its first parent step took 511 ms, lifting the 32-sample moving
average to 33.43 ms despite a steady median near 25.5 ms. The replay
includes startup while the median excludes four warmup steps.

### Cold first decode in an online timing bucket (#1928)

Compared with `7e3dacfd8`, give each step and its KV position the
same normalized exponential weight during the first 32 observations.
For sample j starting at one, use weight 1 / (1 + 7/8 + … + (7/8)^(j−1)).
This keeps a cold first sample from representing an entire window.
Mature and restored buckets continue to use 1/8 for each new step.

Replay the twelve 16-stream Qwen3.5-2B traces with complete sampling
timings from the two tests above. Use both revised runs from the
timing test and all four runs from the bias test, each with and without
bias. Apply the same 30 tokens/s admission test to steps 1–32. Compare
each prediction with median wall time over steps 33–44 as context grows.
The comparison uses the recorded M2 Pro steps and a flat initial cost.

| Measure | Parent | Revised |
| --- | ---: | ---: |
| Estimate after the 511 ms start (next median 25.44 ms) | 33.43 ms | 26.68 ms |
| Mean absolute error across 12 traces | 0.974 ms | 0.206 ms |
| Decisions matching the subsequent speed floor | 11/12 | 12/12 |
| Sustained slow traces held back | 4/4 | 4/4 |

With Go 1.27.5 on M2 Pro, benchmark 32 consecutive updates with
16 streams, 16 more KV tokens per step and a constant 25 ms duration.
Run parent, revised, revised, parent at 500 ms per case and average
the two process results. Clearing the map every 32 steps measured
16.8 versus 18.6 ns per observation. Retaining it measured 16.4
versus 16.8 ns. Neither case allocated per update. This replay
isolates admission accuracy and does not measure server throughput.

### End-to-end short trace after online warmup changes (#1928)

Run `9751810e3` on the 19-core M2 Pro with Go 1.27.5 and Qwen3.5-9B
Q4_K_M (SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use Transformers 5.27.1 for the #1926 short workload, 64 clients,
64 requests, seed 1867, 32 Poisson arrivals/s and one four-token
warmup per server. Start each arm below 5% GPU activity. Every request
used 128 input and 256 greedy output tokens. Use the default GoAI
planner except for the indicated parallel overrides. Use llama-server
b13418 (`b06819177`) with 16 slots, 8192 shared context tokens, full
offload, flash attention and reasoning disabled. One run per row follows
in launch order. ITL is the median of each stream's median token gap.
The final column counts identical response texts against fresh auto.

| Server | Output tok/s | ITL ms | p99 gap ms | Texts matched |
| --- | ---: | ---: | ---: | ---: |
| Fresh auto, 16 slots | 206.90 | 72.30 | 96.01 | 64 |
| Fixed 64 | 246.64 | 236.18 | 312.12 | 58 |
| llama-server | 102.35 | 126.73 | 133.46 | 12 |
| Fixed 24 | 217.43 | 99.62 | 193.16 | 57 |
| Cached auto, 16 slots | 206.69 | 72.35 | 96.03 | 62 |

GoAI reported 108 median reused prompt tokens and llama-server zero.
All 320 responses completed. Each stream met the 100 ms median limit
on both automatic runs and at 24 slots. None did at 64 slots or on
llama-server. Fresh auto reached 95.15% of fixed 24 and 83.89% of
fixed 64. The unrestricted 95% target remains open. Fresh calibration
took 18.89 s. At 512 KV tokens per stream the step grew from 73.57 ms
at 16 to 81.71 ms at 17, reducing aggregate throughput.

The first three cached launches returned 231072, 262144 and 262144
context tokens as host availability grew from 17.41 to 17.84 GiB.
In six subsequent cached launches the complete plan stayed identical.
Repeat cache, off, off, cache three times and time process launch
through the first successful loopback /props response. Median times
were 244.14 ms cached and 196.31 ms off, a 47.83 ms difference.
The server plans also differed in slot count (16 versus four).

### Cached KV capacity and standalone prefill (#1928)

With only the 256-row standalone point measured, the M2 Pro planner
compared the maximum possible context at each scratch size before
applying the cached pool preference. It could reject 512 rows even
when both sizes would serve exactly the same context. Compare the
selected pools instead, retaining the existing draft scratch checks.

Replay the fresh calibration above with a 231072-token cached pool
and 16 slots. At 16.53 GiB of available host memory both builds chose
256 rows. Forcing 512 would have reduced the context to 228416.
At 16.75, 17.00, 17.20 and 17.41 GiB, the revised planner chose 512
instead of 256 with all 231072 tokens retained. At 17.84 GiB both
chose 512 rows and the full 262144-token trained context.

Isolate the two settings on the same parent binary using 16 slots,
231072 shared context tokens, calibration off, no prompt reuse and
speculation off. Send the first long job from #1926 with 8192 input
tokens and four greedy outputs. Run 256, 512, 512 and 256 rows in
separate processes. Discard one warmup per process. Across six timed
requests per setting, median time to first token fell from 25.937 s
to 25.158 s (3.0%). All 16 response hashes matched. The planner
replay checks automatic selection separately from this fixed-size test.

### Q4_K scale loads with one or two trailing rows (#1928)

Compared with `7a517e2ef`, unpack four Q4_K scales and minima at
a time from the three 32-bit words in the block header. Limit this
to the M2 Pro kernel with two full matrix tiles and a trailing dot
product. Extending the same loads to 16 streams slowed the large
Q4_K projections. Advancing a separate tail pointer also slowed Q6_K.

Use the 19-core M2 Pro, Go 1.27.5 and Qwen3.5-9B Q4_K_M
(SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Repeat the 64-slot, four-token prompt protocol from the dot-product
ordering experiment above. Warm up four greedy steps and time 16.
Run parent, revised, revised, parent and reverse that order. Median
aggregate output rates over four processes per build follow.

| Streams | Parent tok/s | Revised tok/s |
| ---: | ---: | ---: |
| 9 | 170.54 | 170.36 |
| 10 | 164.30 | 164.32 |
| 16 | 225.31 | 225.28 |
| 17 | 216.57 | 217.89 |
| 18 | 210.54 | 211.11 |
| 24 | 245.38 | 245.43 |

All 1880 generated tokens per process and the final finite float32
logits matched bit for bit. All 317 width checks and 78 projection
cases also matched. For 12288 outputs and 4096 inputs, the 17-row
Q4_K projection fell from 394.78 to 388.89 µs. These are averages
of two opposite-order process medians over nine timed passes each.

Fresh calibration took 18.49 s and selected 16 slots. At 512 KV
tokens per stream, 16 streams took 73.559 ms and 17 took 80.764 ms.
The seventeenth stream still reduces aggregate throughput.

### Paired Q6_K scales for trailing rows on M2 Pro (#1928)

Compared with `59c793c82`, read two signed Q6_K scales together
for each 32-channel band in the two-tile kernel with a trailing
dot product. The scale offset (192 bytes) and block stride (210)
are both even. Four-byte loads did not consistently help. Reject
the alternate high-bit shifts because some output hashes changed.

Use the same M2 Pro, Go 1.27.5, Qwen3.5-9B Q4_K_M and four-token
greedy protocol as the preceding Q4_K test. Run parent, revised,
revised, parent and reverse that order. Median aggregate tok/s
over four processes per build follow.

| Streams | Parent | Paired scales |
| ---: | ---: | ---: |
| 9 | 170.59 | 169.47 |
| 10 | 164.47 | 164.69 |
| 16 | 225.24 | 225.12 |
| 17 | 217.89 | 218.13 |
| 18 | 211.57 | 212.00 |
| 24 | 245.50 | 245.33 |

Only the 17- and 18-stream cases use the changed load. The full
decode changes are small compared with variation in the controls.
For the 248320 × 4096 Q6_K output projection, the mean of two
opposite-order process medians (nine passes each) fell from
8714.73 to 8555.83 µs at 18 rows and 8155.04 to 8144.19 µs at 17.
All 317 width checks, 78 projection cases, three output projection
widths, generated IDs and finite final logits matched bit for bit.

Fresh calibration selected 16 slots. At 512 KV tokens per stream
the step took 73.708 ms at 16 and 80.893 ms at 17. The seventeenth
stream still reduces total throughput.

### Sharing online timings across serving sessions (#1928)

On `c96558b22`, two sessions inherited a 50 ms two-stream step.
One measured 120 ms for 32 steps. The other measured only single
requests and exited last, restoring the old two-stream estimate.
The next session incorrectly admitted a second stream at a 10 tok/s
floor. Saving only changed mature buckets kept both updates and
rejected the second stream. Explicit forced calibration still resets
prior observations.

Atomic replacement alone lost seven of eight concurrent updates in
each of three trials. With the directory lock, 20 race-enabled runs
of the concurrent test passed. Five further trials each released eight
independent macOS processes together to update disjoint stream counts.
All five records retained every stream count. Writers for the same
bucket still replace that estimate in save order.

On M2 Pro with Go 1.27.5 and CGO disabled, run
`BenchmarkOnlineCalibration` for 300 ms per case, five repetitions
each in parent, revised, revised, parent order. With one changed
bucket, median in-memory shutdown preparation at 256 buckets fell
from 13015 to 4161 ns and from 8192 to 32 bytes. At eight buckets
it rose from 135 to 145 ns and fell from 256 to 32 bytes. Per-step
observation stayed near 20 ns without allocations. These timings
exclude filesystem locking, JSON and disk I/O.

### Sampling a short suffix after a dense prompt hit (#1928)

Compared with `48512d51a`, choose the Metal greedy prefill path by
the number of remaining prompt rows. Include the last token when
the suffix fits the existing tile and step budgets. Count only the
new rows before that sampling token in prefill metrics. Exact hits
still replay one row. Recurrent, draft and preempted continuations
keep the previous schedule.

On a 19-core M2 Pro with Go 1.27.5, serve Qwen3-4B-Instruct-2507
and Qwen3-8B Q4_K_M with two slots, 4096 context, unified KV,
calibration and speculation off. Compare with llama-server b13435
(0c93da0d7) with all layers on Metal and flash attention enabled.
Seed the slot with IDs 1000 through 1127. Append n tokens with IDs
`3000 + (1000*i + 7*n + 17*j) % 8192` for positions j from zero
and passes i from zero through three. Use widths 2, 4, 8, 9, 16, 24,
32, 33, 40, 48, 56, 64 and 65. Request one greedy output. Discard
the first sweep in each of two processes per build and model.

| Model | Parent ms | Revised ms | llama-server ms |
| --- | ---: | ---: | ---: |
| 4B | 80.52 | 62.89 | 125.04 |
| 8B | 130.49 | 102.36 | 138.54 |

Medians cover 78 requests per cell. All 624 suffix requests reused
128 tokens and matched the corresponding text. Each process started
after three idle GPU samples. Load varied during measurement. In
particular, the two 4B llama-server process means were 89.97 and
142.63 ms, so the pooled comparison is not a stable speed ratio.
At 32 new tokens, 4B dropped from 85.34 to 62.89 ms. The excluded
65-token control took 126.79 and 126.60 ms.

For a paired check keep both 4B servers loaded and alternate which
one receives each prompt first. Use the same ID formula at widths
4, 8, 16, 32, 48, 64 and 65 with 16 streamed greedy outputs and
normal EOS handling. All 28 pairs matched text and token counts.
After the first pass, median paired savings over 21 requests were
20.75 ms to first text and 19.78 ms to completion. With two 8B
servers the second load exceeded the available budget by 1.31 GiB.
In separate launches, all 13 suffixes and the seed prompt matched
over 16 outputs. Use that check only for correctness. Setting
`ignore_eos` applies a logit bias and bypasses this optimization.

### Sampling the final dense prefill row with token bias (#1928)

Compared with `ca5c225ba`, a single short dense prompt or suffix
can return the last row's logits directly to the scheduler. The same
sampler as ordinary decode applies token biases, masks and logprob
requests. The existing greedy path still uses argmax. Recurrent
prompts, separate drafts and exact one-row replays keep their
previous sampling schedules.

Repeat the preceding M2 Pro suffix sweep with Go 1.27.5, the same
two Qwen3 Q4_K_M models, 128 cached tokens and `ignore_eos=true`.
This masks EOS with a negative infinite bias. Use two processes per
model and server, discard the first pass of 13 suffix lengths in
each, and report median request milliseconds over 78 requests per
cell. The reference was llama-server b13435 (0c93da0d7).

| Model | Parent ms | Revised ms | llama-server ms |
| --- | ---: | ---: | ---: |
| 4B | 80.48 | 63.32 | 79.51 |
| 8B | 129.72 | 102.72 | 127.39 |

All 624 suffix requests including warmup reused 128 tokens and
matched the corresponding text. At 32 new tokens, 8B went from
132.11 to 102.72 ms. At 33 rows the standalone decode path stayed
in use and measured 129.72 and 128.62 ms.

Compare the two GoAI builds again with 16 outputs, EOS masked, the
seed prompt and the first pass of 13 suffixes. Run once with greedy
selection and once with temperature 0.8, top-k 40 and seed 1234.
All 56 paired texts and cache counts matched. These tests cover
specific prompts and seeds. They do not establish bitwise equality
of logits computed by different matrix kernels.

### Sampling short recurrent prompts without a replay checkpoint (#1928)

Compared with `b46b9e4de`, a paged Qwen3.5 prompt that fits a single
Metal tile can pass the last row directly to the sampler. Record the
rows as a single scan in their physical slot. A reusable prompt still
needs the recurrent state before its last token, so keep the separate
decode when checkpoints are enabled. Resumed scans, MTP and drafts
also retain their previous schedules.

On the 19-core M2 Pro with Go 1.27.5, use Qwen3.5-2B and 9B Q4_K_M
with the hashes listed above. Use two slots, 4096 context, unified
KV, no projector, speculation or calibration, and one greedy output
with `ignore_eos=true` and `cache_prompt=false`. Compare with
llama-server b13435 (0c93da0d7) using all layers on Metal and flash
attention enabled. Warm up with IDs 1000 through 1031. Use the
preceding suffix formula without the 128-token prefix and add width
49 after 48. Discard the first of four sweeps per process. Report
median request times across 84 requests per cell (two processes).

| Model | Parent ms | Revised ms | llama-server ms |
| --- | ---: | ---: | ---: |
| 2B | 38.08 | 33.97 | 60.30 |
| 9B | 128.06 | 112.88 | 208.52 |

At 32 tokens, 9B dropped from 128.29 to 101.46 ms. The excluded
33-row case took 127.91 and 127.81 ms. All GoAI texts matched the
parent. llama-server differed on two 2B prompts per process, one
at 49 rows during warmup and one at 64 rows in the next sweep.
Its median on the remaining 82 timed 2B requests was 60.27 ms.
All 9B texts matched across servers.

For each GoAI build and model, repeat the warmup and first sweep
with 16 outputs, first greedy and then with temperature 0.8, top-k
40 and seed 1234. All 60 paired responses matched on text and cache
counts. These timings do not measure checkpoint-enabled chat.

### Saving recurrent state inside a short prompt tile (#1928)

Compared with `e88ddd8a7`, keep the projections and attention together
while splitting the gated delta scan before the final sampling row.
Copy each layer's state and convolution history into the existing
private prompt checkpoint at that boundary. The last row then advances
the live slot. Full-page replay boundaries keep the shared checkpoint
path. Exact repeats still decode one token.

Use the same 19-core M2 Pro, Go 1.27.5, Qwen3.5 Q4_K_M models,
two slots and 4096 context as above. Enable prompt reuse and ordinary
EOS handling. Disable the projector, calibration and speculation.
For each trial i from zero through two, start with 16 tokens, then
append 8, 2, 4, 9, 16, 24, 32, 33, 40, 48, 49, 56, 64 and 65 tokens
in turn. Use IDs `1000 + (1301*i + 13*prefixLength + 17*j) % 8192`
at zero-based position j in each addition. Request one greedy output
twice per prompt. Discard the first trial and the initial 16-token
requests. Medians in ms cover 56 extensions and 56 exact repeats
per model and build across two processes.

| Model | Server | Extension | Repeat |
| --- | --- | ---: | ---: |
| 2B | Parent | 39.46 | 10.68 |
| 2B | Revised | 35.48 | 10.61 |
| 2B | llama-server b13435 | 56.72 | 20.54 |
| 9B | Parent | 129.08 | 34.02 |
| 9B | Revised | 117.79 | 34.18 |
| 9B | llama-server b13435 | 199.45 | 65.15 |

All 1080 responses including warmups matched on text. Both GoAI builds
reused the full preceding prompt for extensions and all but one token
on repeats. llama-server reported different reuse counts on repeats.
At 32 added tokens the 9B median fell from 128.9 to 104.3 ms.
For an eight-output check, repeat each prompt with additions of
16, 8, 9, 31, 34, 48 and 64 tokens and EOS masked. Run greedy and
temperature 0.8 with top-k 40 and seed 1234. All 56 paired GoAI
responses matched on text and hit counts.

### Sharing a full-page replay checkpoint during prefill (#1928)

Compared with `c1e39ee90`, a short Qwen3.5 extension ending one
token past a page boundary can save the preceding recurrent state
directly into the shared cache. Publish the snapshot after the GPU
finishes. Keep the final writable page private and preserve separate
stops for context shifts. A second active slot can attach the shared
page and restore the saved state.

Repeat the preceding M2 Pro Qwen3.5 experiment with Go 1.27.5 and
llama-server b13435 (0c93da0d7). Use the same token formula, two
slots, 4096 context, unified KV, one greedy output and exact repeats.
Start each trial with 17 tokens, append 16, then append 32 seven
times. Discard the first of three trials and the initial prompt in
each trial. Medians in ms cover 32 extensions and 32 repeats per
build and model over two processes.

| Model | Server | Extension | Repeat |
| --- | --- | ---: | ---: |
| 2B | Parent | 38.98 | 10.66 |
| 2B | Revised | 33.13 | 11.12 |
| 2B | llama-server | 56.58 | 20.51 |
| 9B | Parent | 128.52 | 33.95 |
| 9B | Revised | 103.43 | 34.05 |
| 9B | llama-server | 199.77 | 65.30 |

All 216 paired GoAI responses matched on text and hit counts.
llama-server differed on two timed 2B prompts and one 9B warmup
prompt per process, including their repeats. On just the 28 matched
2B extensions, the parent, revised and reference medians were 38.94,
33.07 and 56.58 ms. The revised 2B repeat median rose by 0.46 ms.

For each extension width in 2, 4, 8, 9, 16, 24 and 32, seed a
separate prompt of 65 minus that width with one output. Extend it to
65 tokens and request eight outputs twice with EOS masked. Compare
greedy and temperature 0.8 with top-k 40 and seed 1234. All 56
eight-token comparisons matched between GoAI builds. Every exact
repeat reused 64 tokens.

### Live recurrent extensions with snapshots disabled (#1928)

Compared with `a96fd24a9`, continue a short paged prompt directly
from its slot's recurrent state and sample the final prefill row.
No snapshot is needed when the caller has disabled checkpointing.
Exact repeats still require a fresh pass if the slot cannot rewind.
Draft, preemption, context shift and projection-width checks remain
in effect.

Use the same 19-core M2 Pro, Go 1.27.5, Qwen3.5 Q4_K_M models,
two slots, unified KV and 4096 context. Disable speculation, the
projector and calibration. Set `--cache-ram 0 --ctx-checkpoints 0`.
Use the token formula from the private checkpoint experiment. Start
each trial with 16 tokens, then append 8, 2, 4, 9, 16, 24, 32, 33,
40, 48, 49, 56, 64 and 65 tokens in turn without repeating the
prompt. Request one greedy token each time. Discard the first of
four trials and the initial prompt. Medians in ms cover 84 extensions
per build and model over two processes.

| Model | Parent | Revised | llama-server b13435 |
| --- | ---: | ---: | ---: |
| 2B | 44.27 | 34.90 | 49.88 |
| 9B | 137.83 | 113.13 | 218.22 |

All 720 responses including warmups matched on text and hit counts.
GPU activity varied after startup. The 9B process medians were
142.77 and 128.42 ms for the parent, 112.65 and 113.25 ms for the
revision, and 251.50 and 187.35 ms for llama-server. The pooled
latencies reflect this workload and the changing GPU load.

Measure allocation separately on 9B with a 1024-token pool, two
slots, context 512 and IDs 1000 through 1031. Warm each operation,
time six iterations from position zero and run parent, revised,
revised, parent. Reusing the decoder's token and position arrays
reduced average Go heap bytes per operation as follows.

| Operation | Parent B/op | Revised B/op |
| --- | ---: | ---: |
| Cache only | 18752 | 2380 |
| Greedy prefill | 18749 | 2380 |
| Prefill with scores | 10616 | 2424 |
| One decode and 31 prompt rows | 8771 | 4667 |

The arrays retain up to 32 KiB per decoder on arm64. Isolated
greedy prefill took 100.67 and 100.49 ms respectively. The scheduler
saves a separate decode on eligible extensions.

For a longer output check, seed each extension with a fresh 32-token
prefix and one output. Append each of the 14 widths above, request
eight tokens and mask EOS. Use greedy sampling and temperature 0.8
with top-k 40 and seed 1234. All 56 eight-token comparisons matched
between the GoAI builds and each extension reused all 32 input tokens.

### Reusing the last batched Metal logit row (#1928)

Compared with `bd2718169`, a matching idle slot can reuse the
decoder's last single-row result. The scheduler samples again using
the new request's settings. It evaluates zero model rows on an exact
hit, down from one. Any intervening model pass invalidates the row.
There is no additional persistent copy of KV or vocabulary scores.

On the 19-core M2 Pro with Go 1.27.5, run Qwen3-4B-Instruct-2507
and Qwen3.5-9B Q4_K_M with two slots, unified KV, context 4096,
prompt reuse on, calibration and speculation off. Compare with
llama-server b13435 (0c93da0d7) with flash attention enabled and
all layers on Metal. For trials i from zero through two, request one
greedy output for n = 8, 32, 65 and 257 tokens with IDs
`1000 + (1301*i + 17*j + 11*n) % 8192` at zero-based position j.
Send each prompt four times before moving on. Discard trial zero.
Medians in ms cover 16 first requests and 48 repeats per cell over
two processes.

| Model | Server | First request | Exact repeat |
| --- | --- | ---: | ---: |
| 4B | Parent | 92.42 | 19.92 |
| 4B | Revised | 93.25 | 0.59 |
| 4B | llama-server | 125.87 | 19.96 |
| 9B | Parent | 172.87 | 39.36 |
| 9B | Revised | 157.31 | 0.71 |
| 9B | llama-server | 272.26 | 72.85 |

All GoAI texts matched. The reference differed on the three repeats
of one timed 4B prompt and on one 9B warmup prompt including its
repeats in each process. The revised server reused n tokens on repeat,
the parent n−1. This measurement is specific to consecutive exact
repeats. First-request timings varied with GPU activity.

For three 128-token histories per model, request fresh logits, force
token 1234 then 5678 on successive hits and request three logprobs.
Remove the bias and generate eight tokens with EOS masked. Each
continuation matched a fresh generation with caching disabled.
Bypassing the cache evaluated the full prompt. Earlier KV prefixes
could still be available to later cache-enabled requests.

### Long Q6_K reductions at 18 streams (#1928)

Compared with `982cdb3c5`, use the same two trailing dot products
for long Q6_K projections as for 4096 inputs on M2 Pro. The previous
exception predated the compact tail layout and paired scale loads.
On 4096 outputs and 12288 inputs the old matrix tile took 564.34 µs
and the two dot products took 491.05 µs. Run revised, parent, parent,
revised and average the two process medians of nine warm measurements.

On the 19-core M2 Pro with Go 1.27.5 and Qwen3.5-9B Q4_K_M, repeat
the four-token protocol from the dot-product ordering experiment.
Use 64 slots, 512 positions per stream and an 8192-token shared pool.
Warm up four steps, then time 16. Run parent, revised, revised,
parent and reverse that order. Median aggregate output tokens/s follow.

| Streams | Parent | Revised |
| ---: | ---: | ---: |
| 16 | 222.90 | 225.21 |
| 17 | 218.18 | 217.89 |
| 18 | 211.95 | 214.94 |
| 24 | 245.06 | 245.31 |

Only 18 streams use the changed path. All four revised runs at that
width exceeded all four parent runs. All 1500 greedy token IDs per
process matched. Final logits were finite and identical except for
the last two rows at 18 streams, where summation order changed.
Their relative L2 differences from the parent were 0.000355 and
0.000369. Both winners matched. In the ragged projection test the
last eight outputs of each trailing row had relative L2 error below
2.1e-7 against float64 dot products of the same half operands.

Fresh calibration with `--calibrate=only -ub 18` took 13.092 s and
kept 16 slots. With 512 KV tokens per stream the steps took 73.601,
80.718 and 86.738 ms at 16, 17 and 18 streams. The seventeenth
stream still reduces total throughput.

### Q6_K scale pairs at 10 and 19–24 streams (#1928)

Compared with `f30c65d7f`, load adjacent signed scales together
for three tiles or two trailing rows. At 9 and 16 streams the same
change slowed the 248320 × 4096 output head from 5578 to 6054 µs
and from 7301 to 7376 µs, so both widths retain scalar loads.
On the final build the head took 6466 versus 6538 µs at 10 streams
and 9914 versus 9987 µs at 24. These are averages of two opposite-order
process medians with nine timed passes each.

Repeat the preceding 64-slot Qwen3.5-9B Q4_K_M greedy protocol on
the 19-core M2 Pro with Go 1.27.5. Run parent, revised, revised,
parent and reverse that order. Median aggregate output tokens/s follow.

| Streams | Parent | Revised |
| ---: | ---: | ---: |
| 9 | 170.63 | 170.64 |
| 10 | 164.34 | 165.03 |
| 16 | 224.91 | 225.08 |
| 17 | 218.03 | 218.00 |
| 18 | 214.62 | 214.83 |
| 19 | 200.84 | 201.30 |
| 24 | 245.27 | 245.71 |

All 2260 greedy IDs and final finite logits per process matched bit
for bit, as did 317 projection width checks and seven head widths.
At 19 and 24 streams every revised run exceeded every parent run.
At 10 streams the ranges overlapped. The other widths are controls.

Fresh calibration took 18.573 s and kept 16 slots. With 512 KV tokens
per stream the step grew from 73.732 ms at 16 to 80.776 ms at 17.

### Tokenizer cost before Metal planning (#1928)

Compared with `3aa829a8c`, store BPE pairs of up to 15 bytes in
a pointer-free key that includes the split and total length. Longer
pairs use the two original substrings. The Qwen3.8-27B Q4_K_M
checkpoint in Step 0 has 247587 merge rules, of which 196012 fit
the compact key. Opening its GGUF and using its tokenizer requires
no GPU allocation for the decoder.

Set `GOAI_BENCH_QWEN35_GGUF` to that file and run
`go test ./nlp -run '^$' -bench '^BenchmarkBPEGGUFCheckpoint$' -benchtime=350ms`.
Use the same benchmark on the parent. On the M2 Pro with Go 1.27.5,
run parent, revised, revised, parent and reverse the order. Medians
over four processes per build follow.

| Operation | Parent | Revised |
| --- | ---: | ---: |
| Build tokenizer from parsed metadata | 16.85 ms | 13.52 ms |
| Allocated bytes per build | 43,155,301 | 28,108,099 |
| Encode code | 314.15 µs | 256.59 µs |
| Encode multilingual text | 542.45 µs | 450.42 µs |
| Encode long pieces | 1846.49 µs | 1554.86 µs |

All 6336 prompt IDs matched across the three workloads. Encoding
allocation counts stayed at 20, 25 and 281 respectively. The 11
checkpoint fixtures also matched their llama.cpp prompt IDs.

Time `gollama -m MODEL --calibrate=only` from process launch to exit.
Discard one cold launch per build and repeat the eight-process order
twice. Median cached planning on Qwen3.5-9B fell from 84.34 to
80.02 ms. Fresh calibration measured 18.507 and 18.514 s, with 16
slots in both cases. Including startup and exit took 20.085 and
20.091 s respectively.

The 27B fit check still refused the model. At 18.03 GiB host
availability and 24.96 GiB Metal availability, the default 3.20 GiB
reserve left a 3.76 GiB shortfall. A single slot at 4096 tokens
requires 21.79 GiB of host availability including that reserve, or
21.67 GiB with Q8 KV. Pageout and swapout counters stayed unchanged
during the initial fit check. No 27B generation speed was measured.

### Long BPE pieces in serving prompts (#1928)

Compared with `6e3c2b88c`, GGUF and GPT-2 share a heap built from
the initial pairs in linear time. Each encode call reuses its links
and heap across long pieces. A merge removes a boundary, so checking
the end of a pending pair detects obsolete candidates without a
separate version array.

Repeat the preceding M2 Pro Qwen3.8-27B tokenizer protocol with
Go 1.27.5, 350 ms samples and four processes per build. Include
`BenchmarkBPEMergeHeap1000` and `BenchmarkBPEMergeHeap4000` using
the GPT-2 ranks fixture. Medians follow.

| Input | Parent µs | Revised µs | Parent B/op | Revised B/op |
| --- | ---: | ---: | ---: | ---: |
| Qwen code | 257.54 | 254.59 | 40064 | 40064 |
| Qwen multilingual | 457.58 | 448.45 | 41824 | 41824 |
| Qwen long | 1548.74 | 1419.44 | 963816 | 105208 |
| GPT-2 1000 digits | 99.96 | 83.00 | 114625 | 98241 |
| GPT-2 4000 digits | 503.97 | 438.65 | 453184 | 387648 |

Qwen long dropped from 281 to 18 allocations per encode. For
additional coverage, generate 64 runs per alphabet using a uint32
seed of 43. Run i starting at zero has 129 + (73i mod 257) runes.
Before each rune update the seed to 1664525 × seed + 1013904223
modulo 2³². Index the alphabet by (seed >> 12) modulo its rune
count. Append `\nfunc xyz() {}\n` after each run. Encoding time
fell 14.8% with lowercase ASCII letters, 14.1% with `ab` and 8.4%
with `日本語`. All 35935 token IDs across the six Qwen inputs matched.

The short-piece control `BenchmarkBPEGGUFEncode` took 1.1% longer
in the first comparison. Repeating the process order twice at 750 ms
per sample gave 3.950 versus 3.965 ms with overlapping ranges and
34 allocations on both builds. These are CPU tokenizer measurements.

### Explicit ngram-map-k lookup on M2 Pro (#1877)

Compare `6df6efc17`, the revised server and llama-server b13435
(`0c93da0d7`, macOS arm64). Repeat the 114-token TinyLlama code-copy
test from the ngram-simple section using Go 1.27.5, 64 greedy streamed
outputs, four slots, 8192 unified context tokens and no prompt cache.
Use `--spec-type ngram-map-k`, disable calibration on GoAI and use full
offload, flash attention and a 2048-token slot limit on llama-server.
The parent accepted the options but used variable-length lookup.

Run revised, parent, llama-server and reverse the order for the defaults.
For N=4 and M=8 run parent, revised, llama-server and reverse the order.
After one warmup, time three bursts per client count per process. Report
the mean of the two process medians in aggregate output tokens/s.

| Requested N, M | Server | 1 client | 4 clients |
| --- | --- | ---: | ---: |
| 12, 48 | Parent | 520.55 | 666.83 |
| 12, 48 | Revised | 596.52 | 673.81 |
| 12, 48 | llama-server | 471.72 | 640.04 |
| 4, 8 | Parent | 520.88 | 666.93 |
| 4, 8 | Revised | 511.87 | 643.65 |
| 4, 8 | llama-server | 345.16 | 455.29 |

Honoring the eight-token draft limit lowered throughput relative to the
parent. With the same sizes and 99 required hits, GoAI made no proposals
and measured 168.24 and 357.04 tokens/s. Disabling speculation gave
168.86 and 356.35 tokens/s. All 210 timed responses including those two
controls matched. This prompt contains repeated code that favors copying.

For 256 consecutive misses after 32768 distinct prompt tokens, the
median of three 400 ms samples of `BenchmarkNgramMapLookup` was 1.78 ms
including index construction versus 4.96 ms for repeated suffix scans.
The index allocated 4.92 MB per request while the scan allocated zero.

### Memory for ngram-map-k histories (#1877)

Compared with `56c3ad3ed`, store a position per key. Allocate repeat
counts only when the hit threshold exceeds one and a key repeats.
Record limits only for rejected drafts. For more than 4096 candidate
windows, sample 256 keys across the history to size the table. The
sample affects allocation only. Estimating from the first 256 distinct
keys instead allocated 4.74 MB on a 128K prompt with a diverse prefix
and a repeated suffix.

Use Go 1.27.5 on M2 Pro, N=12, M=48, a 24-token proposal budget and
256 successive one-token history extensions. Include index construction
and report half of each proposal as accepted, rounding down. Use distinct
ascending IDs, a repeated cycle of IDs 0–63 or 512 ascending IDs followed
by zeros. For document input, tokenize the parent version of this file
with the Step 0 Qwen3.8-27B tokenizer and cycle the IDs as needed.
Run parent, revised, revised, parent and reverse the order. The table
gives medians over four 250 ms samples per build. MB is decimal.

| Prompt | Parent ms | Revised ms | Parent MB/op | Revised MB/op |
| --- | ---: | ---: | ---: | ---: |
| 32768 distinct | 1.652 | 0.570 | 4.920 | 1.192 |
| 32768 periodic | 0.633 | 0.549 | 0.328 | 0.024 |
| 32768 document | 1.505 | 0.603 | 3.931 | 1.193 |
| 32768 document, two hits required | 1.496 | 0.689 | 3.932 | 1.267 |
| 131072 document | 6.601 | 2.337 | 18.765 | 4.740 |
| 131072 with 512 distinct at the start | 2.293 | 2.111 | 0.328 | 0.038 |
| 262144 distinct | 14.497 | 4.482 | 41.657 | 9.468 |

For proposal parity append document tokens 43 through 1399 to its first
32768 tokens, one at a time. Use N in 1, 2, 4, 12, 35 and 1024, M=32
and minimum hits in 1, 2 and 7. At history length L allow 1 + L mod 31
guesses and accept L mod (proposal length + 1). The 18 traces matched
on every proposal length and all 110871 proposed IDs.

Repeat the preceding 114-token TinyLlama streaming setup with default
ngram-map-k parameters. Launch parent, revised, llama-server b13435 and
reverse the order. The mean of two process medians was 591.85, 598.41
and 497.20 output tokens/s respectively at one client. Four clients
reached 673.64, 673.47 and 643.65. All 90 timed responses matched.
The short prompt shows little overall change from the parent.

### Four-continuation speculative lookup on M2 Pro (#1877)

Compare `a29376809`, the revised GoAI server and llama-server b13435
(`0c93da0d7`, macOS arm64). Repeat the 114-token TinyLlama code-copy
test with Go 1.27.5, 64 greedy streamed outputs, four slots, 8192
unified context tokens and no prompt cache. Use `--spec-type ngram-map-k4v`,
disable calibration on GoAI and enable full offload, flash attention and a
2048-token slot limit on llama-server. The parent used variable-length
lookup for this mode.

Run parent, revised, llama-server and reverse the order. For N=4
and M=8 run revised, llama-server, the two GoAI controls below,
llama-server, revised. Warm up once per client count and time three
bursts. Report mean process medians in aggregate output tokens/s.

| Server | N | M | 1 client | 4 clients |
| --- | ---: | ---: | ---: | ---: |
| Parent | variable | 24 | 513.14 | 665.62 |
| Revised | 12 | 48 | 597.06 | 674.38 |
| llama-server | 12 | 48 | 498.89 | 643.41 |
| Revised | 4 | 8 | 525.52 | 633.02 |
| llama-server | 4 | 8 | 345.40 | 455.60 |

With N=4, M=8 and 99 required hits, GoAI proposed no drafts and
measured 166.15 and 356.07 tokens/s. Disabling speculation gave
167.21 and 356.88. All 180 timed response texts matched. This input
favors copying. The selection tests separately exercise ties, a
dominant continuation that differs from the newest match, a fifth
distinct continuation and a change of winner after a rejection.

### Chained ngram-mod lookup on M2 Pro (#1877)

The `--spec-default` preset selects `--spec-type ngram-mod`. Compared
with `499d86b81`, the scheduler now indexes the latest observed
successor of each key and chains those predictions. Each request
checks the matching IDs in its own history. A chain of 48 qualifies
even when the shared verification budget permits only 47 guesses.

Use Go 1.27.5 with CGO disabled on M2 Pro. Tokenize the parent version
of this document with the Step 0 Qwen3.8-27B tokenizer. Cycle the IDs
as needed to form a prompt and 256 following tokens. For the copy case
replace those 256 tokens with prompt IDs 100 through 355, zero-based.
Use a 24-token match, minimum 48 and maximum 64. Verify up to 47
predictions against the supplied continuation, then advance past the
matches and one ordinary token. Include index construction. Medians
over three 250 ms samples follow.

| Prompt tokens | Following text, µs | Copy, µs | Copy matched / proposed | MB allocated per replay |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 53.86 | 53.48 | 227 / 227 | 0.148 |
| 32768 | 511.88 | 452.92 | 226 / 243 | 1.192 |
| 131072 | 2179.14 | 2270.51 | 224 / 294 | 4.739 |

The unmodified continuations produced no drafts. These figures
measure CPU matching with recorded IDs under concurrent machine
load. They exclude model execution.

For the server comparison use the preceding 114-token TinyLlama
code-copy setup on Go 1.27.5, with four slots, 8192 unified context
tokens, 64 greedy streamed outputs and no prompt cache. Disable
calibration on GoAI. Use llama-server b13435 with Metal offload,
flash attention and a 2048-token per-slot cap. Exclude preliminary
runs that overlapped other GPU tests. Require three consecutive
utilization readings below 5% before each launch.

Run parent, revised, llama-server and reverse the order. For a
four-token match and one to eight predictions, run revised,
llama-server, the two controls below, llama-server, revised. Use one
warmup and three timed bursts at each client count. Average the two
process medians in aggregate output tokens/s.

| Server | Match | Minimum | Maximum | 1 client | 4 clients |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent, variable lookup | variable | — | 24 | 526.48 | 646.27 |
| Revised | 24 | 48 | 64 | 605.04 | 667.77 |
| llama-server | 24 | 48 | 64 | 578.25 | 713.95 |
| Revised | 4 | 1 | 8 | 506.05 | 632.17 |
| llama-server | 4 | 1 | 8 | 334.47 | 449.64 |

With a four-token match and both draft lengths zero, GoAI made no
proposals and measured 155.37 and 356.57 tokens/s. Disabling
speculation gave 169.45 and 360.03. At the default ngram-mod sizes
llama-server led at four clients. An experiment splitting remaining
verification rows evenly among active requests lowered four-client
throughput from 674.07 to 649.74 tokens/s in two opposite-order
process pairs, so the scheduler keeps its rotating allocation.
All 240 timed response texts matched, including that experiment.

### Default Qwen3.8-27B startup with file-cache accounting (#1928)

On the tree merged as `40d201e37`, start the Step 0 Qwen3.8-27B
Q4_K_M file with only `-m` and an unused loopback port. Use an empty
calibration cache, Go 1.27.5 and the 32 GiB M2 Pro. The server reported
23.11 GiB available on the host, a 24.96 GiB Metal limit and a 1 GiB
margin. It selected one slot, 58080 tokens of shared F16 KV and a
512-row prefill chunk. Calibration was provisional and took 16.755 s.
The first successful /props response arrived after 18.256 s.

A greedy chat request with thinking disabled asked for 17 times 23.
It returned 391 in 0.801 s with 28 prompt tokens and four completion
tokens. System-wide pageouts increased by 14 during startup and stayed
flat through the request and shutdown. Swapouts stayed flat throughout.
This short request leaves the concurrent full-context gate open.

### Qwen3.8-27B single-stream retention after a cold start (#1928)

Compared with `82c638c6c`, give the two single-stream decode samples
the full calibration deadline. Wider batches still reserve the final
third for other probes. A cold first decode can take longer than the
time left in the original two-thirds window. Skipping the short sample
then prevents the closing drift check from validating the run.

In a clock-controlled replay, use one slot, a 20 s budget, a 120 ms
initial estimate, 112 and 135 ms short and long steps, and 10 ms per
prompt token. Add an initial delay to the first decode only. At 6, 7
and 8 s of delay the parent estimated the 512-token point and marked
calibration provisional. The revised probe measured both points and
finished in 17.988, 16.428 and 17.428 s. At 9 s both builds remained
provisional. A separate regression test injects drift after a cold
start and verifies that the result still stays provisional.

On the 32 GiB M2 Pro with Go 1.27.5, use Qwen3.8-27B Q4_K_M
(SHA-256 `53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb`).
The preliminary `a650bf136` run measured the 16K point but estimated
the short point. A separate llama-server process started during the
next launch, which failed. Exclude both from the interleaved comparison.
The replay isolates the scheduling effect from changes in host load.

On the revised build use the 512-token public-libraries essay prompt
and 256 greedy streamed outputs. Check for less than 5% GPU activity
before each launch and request. Use the defaults except for the port,
`--parallel 1` on the explicit arm and `--speculative off` on the off
arm. For each of three rounds run off then auto. Start with automatic
capacity for off and explicit capacity for auto. Reverse those orders
in round two. Divide 255 by seconds from first to last streamed text
and take the median over three requests per cell.

| Speculation | Automatic tok/s | Explicit one slot tok/s | Retained |
| --- | ---: | ---: | ---: |
| Off | 9.0748 | 9.0761 | 99.99% |
| Auto | 9.0099 | 8.9343 | 100.85% |

All twelve texts matched. All four initial calibrations were fresh
(12.605–17.041 s) and the next eight launches hit the cache. Every
plan chose one slot. Context varied from 34880 to 88128 tokens with
host availability. Five requests coincided with system-wide pageouts
and two with swapouts. Both speed comparisons cleared 98%. These
runs do not establish stable cached plans or the separate concurrent
maximum-context requirement.

## Metal requests after idle

GoAI served the local Qwen3.8-27B Q4_K_M checkpoint (19,403,678,976
bytes, 18.06 GiB) on a 19-core M2 Pro with 32 GiB on AC power. One
slot received prompt token 9707 and generated one greedy token on each
localhost request. The context was 256 tokens. Prompt caching, speculation
and calibration were off. Five initial requests warmed the loaded model.

A diagnostic timestamped the ordinary Metal recorder immediately before
commit using `CLOCK_UPTIME_RAW`. After completion it read GPU start and
end times on the same host clock. Every request had one evaluated prompt
token, zero cached tokens and the same output ID (13) and log probability.
Each measured pause was bracketed by a request immediately before it and
a second request immediately after the timed response. The two sweeps
ran in opposite order. The table gives commit-to-first-GPU-start delay
in milliseconds. The last column counts device-utilization samples at
or above 5% during the two pauses. [Metal timestamp semantics](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)

| Idle seconds | Ascending sweep | Descending sweep | Immediate repeats | Busy samples, ascending / descending |
|---:|---:|---:|---:|---:|
| 1 | 79.05 | 0.61 | 1.13 / 0.53 | 0 of 1 / 1 of 1 |
| 3 | 219.53 | 276.64 | 3.47 / 0.52 | 2 of 2 / 0 of 2 |
| 10 | 214.74 | 324.62 | 0.78 / 1.08 | 0 of 5 / 0 of 5 |
| 60 | 310.41 | 278.47 | 0.54 / 0.54 | 3 of 30 / 0 of 30 |
| 300 | 6,832.35 | 1,539.54 | 0.46 / 0.57 | 61 of 148 / 37 of 148 |

On the quieter 10-second run the GPU executed for 109.1 ms and the
request took 329.2 ms. The quiet 60-second run took 393.0 ms end to end.
Both five-minute intervals overlapped other GPU work. Their delays
describe an idle server on a shared machine and do not establish the
five-minute delay of an idle device.

A second server alternated no heartbeat with a one-thread compute kernel
on the same production command queue, using a single four-byte buffer.
Both 500 ms and 1,000 ms intervals completed real Metal commands. After
ten seconds the four heartbeat trials still waited 285.9–329.2 ms for
model execution. Immediate repeats waited 0.5–0.8 ms. An untreated
three-second trial overlapped severe system contention and waited over
100 seconds. We excluded it from treatment comparisons. The small kernel
alone did not solve the observed stall on this machine.
[ds4 queue keep-alive source](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_metal.m#L11751-L11757)

Explicit residency gave a second control. The same 27B server attached
401 weight buffers (18,673,434,624 bytes) to a Metal residency set and
requested residency before the pause. The comparison used off/on and
on/off orders in one process. Three-second starts took 164–226 ms with
residency off and 210–211 ms with it on. At ten seconds, the corresponding
ranges were 231–263 ms and 205–217 ms. Every immediate repeat started
within 1.1 ms. The set covered the mapped and uploaded weight buffers
registered by this probe. Metal's timestamps measure the stall but do
not identify which allocations or driver operations caused it.

### Reading from the model during idle

On Qwen3.5-0.8B MTP Q4_K_M, the same untreated 10-second test waited
10.5–10.6 ms before GPU execution. A diagnostic kernel then declared
151 weight buffers to Metal, read one byte from each through a GPU
address table and wrote the bytes to a scratch buffer. Those allocations
totalled 523,223,040 bytes. The kernel ran on the model queue every
500 ms during the selected intervals. It did not issue a model forward.
All 52 small-model control and treatment requests returned token 13 with
the same log probability.

| Pause | Median start delay, off / on | Median HTTP time, off / on |
|---:|---:|---:|
| 3 s | 11.00 / 0.90 ms | 25.71 / 14.61 ms |
| 10 s | 12.47 / 0.91 ms | 26.58 / 14.15 ms |

Each cell uses two observations in reversed arm order. In the complete
GPU-energy sampling windows inside the 10-second pauses, the Energy
Model counter reported 0.97 and 1.27 mW with the probe disabled and
1.72 and 1.55 mW with it enabled. Each observation covered six seconds.
These short GPU-only samples do not establish battery-life impact.

A three-arm check on the same small model used the same kernel and
queue for both active arms. After ten seconds, disabled pulses gave
9.79 and 13.21 ms commit-to-start. Reading a scratch byte every
500 ms gave 7.11 and 9.84 ms. Reading each weight buffer at the same
frequency gave 0.72 and 1.71 ms. All 23 requests returned the same
token and log probability. Other GPU activity overlapped this series,
so its device-energy counters cannot isolate the cost of each arm.

### Keeping an idle model mapped

gollama now reads one byte of every weight and decoder buffer twice a
second while the scheduler is idle. We timed whole HTTP requests on the
same 19-core M2 Pro on AC power. Each request evaluated one prompt token
and generated one, without prompt reuse, speculation or calibration, in
one slot with 256 tokens of context. After each pause a second request
followed at once. Every cell lists both runs, with the arms in opposite
order and a fresh server for each. All replies had the same text. Before
the start of each run the GPU was idle, and at most one utilization
sample per pause reached 5%.

| Model | Pause | `--keep-warm 0` | `--keep-warm 600` | Immediate repeat, off / on |
|---|---:|---:|---:|---:|
| Qwen3.8-27B Q4_K_M | 3 s | 348, 343 ms | 119, 123 ms | 110 / 114 ms |
| Qwen3.8-27B Q4_K_M | 10 s | 355, 353 ms | 119, 118 ms | 110 / 115 ms |
| Qwen3.8-27B Q4_K_M | 60 s | 353, 352 ms | 122, 120 ms | 110 / 114 ms |
| Qwen3.8-27B Q4_K_M | 300 s | 402 ms | 124 ms | 110 / 116 ms |
| Qwen3.6-35B-A3B Q4_K_M | 3 s | 287, 283 ms | 30, 33 ms | 26 / 24 ms |
| Qwen3.6-35B-A3B Q4_K_M | 10 s | 284, 285 ms | 34, 32 ms | 25 / 25 ms |
| Qwen3.5-9B Q4_K_M | 10 s | 125, 136 ms | 42, 47 ms | 33 / 37 ms |
| Qwen3-4B Q4_K_M | 10 s | 75, 72 ms | 31, 32 ms | 20 / 24 ms |

The five-minute row is a single pair. On the three dense models the
repeat right after the first request is 3 to 6 ms slower with the reads.
We did not find the cause.

The 27B has 18 GiB of weights. A first version skipped the buffers mapped
directly from the GGUF file, which hold most of them, and gained nothing
(346–351 ms). Reading a few buffers is not enough, so a test checks that
every weight type is covered.

On the idle 27B server, the GPU energy counter read 0.9–2.1 mW without
the reads and 1.5–2.7 mW with them, over 12 windows of five seconds
each. The means are 1.2 and 1.8 mW. The process used 0.28 s of CPU time
in 30 s instead of none. The energy counter covers the GPU alone.

The reads stop `--keep-warm` seconds after the last request (300 by
default), on battery power, in low power mode, when the kernel reports
memory pressure, and at a serious thermal state. They start again with
the next request.

## Acceptance run on M2 Pro, 2026-12-24 (#1928)

All runs use an M2 Pro (19 GPU cores, 32 GiB) and Q4_K_M checkpoints. Each
server is a new process that starts when no other program loads the GPU.

### Startup

The first run found two faults. Three cached starts of Qwen3.5-9B printed
pools of 549,760, 548,416 and 548,896 tokens. The calibration stored the
largest pool that fit at that moment, so a few MiB less free memory gave a
new plan. The plan now leaves headroom and stores the smaller size.

| Checkpoint | Calibration | Cold start | Cached starts | `--calibrate off` | Four cached plans |
|---|---:|---:|---:|---:|---|
| Qwen3.5-9B | 14.1 s | 16.1 s | 0.38–0.42 s | 0.34–0.36 s | identical |
| Qwen3-8B | 15.8 s | 18.0 s | 0.30–0.33 s | 0.32–0.33 s | identical |
| Qwen3-4B | 17.0 s | 18.7 s | 0.18–0.20 s | 0.15–0.19 s | identical |

The 9B row takes the start times from a repeat of five pairs. The added time
was 30 to 70 ms per pair, 50 ms in the median. In the first series two cached
starts took 2.49 s while another program used the GPU.

The second fault concerns granite-4.2-3b. Its first calibration ended as
provisional after 17.6 s, so gollama did not store it and calibrated again on
the next start. The calibration measures one stream at the beginning and at
the end and rejected a change above 3 %. Its own load warms the GPU:

| Checkpoint | First | Last | Change |
|---|---:|---:|---:|
| granite-4.2-3b | 16.65 ms | 16.77 ms | 0.7 % |
| granite-4.2-3b | 16.70 ms | 17.07 ms | 2.2 % |
| granite-4.2-3b | 17.38 ms | 17.40 ms | 0.1 % |
| granite-4.2-3b | 17.36 ms | 17.51 ms | 0.9 % |
| Qwen3-4B | 18.59 ms | 18.95 ms | 1.9 % |
| Qwen3-4B | 18.58 ms | 18.85 ms | 1.5 % |

These six runs passed, but they come close to the limit. We did not record
the change in the run that failed. A change of 3 to 6 % now gets a second
look and passes if that stays within 6 % too. Larger changes, or no time
for the second look, still make the result provisional.

### One stream

Median of three interleaved runs, 256 greedy tokens after about 800 prompt
tokens. All twelve texts per model match.

| Checkpoint | Speculation | Automatic | `--parallel 1` | Ratio |
|---|---|---:|---:|---:|
| Qwen3.5-9B | off | 31.48 | 31.45 | 1.001 |
| Qwen3.5-9B | auto | 31.37 | 31.40 | 0.999 |
| Qwen3-8B | off | 33.45 | 33.47 | 0.999 |
| Qwen3-8B | auto | 33.27 | 33.26 | 1.000 |
| Qwen3.8-27B | off | 9.12 | 9.12 | 0.999 |
| Qwen3.8-27B | auto | 9.06 | 9.07 | 1.000 |

The unit is tokens per second. The target is a ratio of at least 0.98.

### Concurrent clients

64 requests on Qwen3.5-9B with 144 prompt tokens (median) and 256 output
tokens, seed 1867, 32 arrivals per second. The automatic plan runs before
and after the fixed one.

| Client cap | Automatic | Best fixed `--parallel` | Ratio | Median token gap, automatic / fixed |
|---:|---:|---:|---:|---:|
| 4 | 77.8, 78.7 | 78.2 (4) | 1.00 | 52 / 52 ms |
| 8 | 113.5, 112.7 | 114.1 (8) | 0.99 | 64, 67 / 68 ms |
| 16 | 152.7, 153.3 | 151.5 (16) | 1.01 | 85 / 85 ms |
| 64 | 153.1, 153.0 | 173.4 (64) | 0.88 | 86 / 229 ms |

Speeds are tokens per second over all clients. At 64 clients the balanced
profile keeps 16 slots, because 64 slots stretch the gap between tokens to
229 ms. The target of 95 % of the best fixed setting and the target of at
most 100 ms exclude each other there. `--parallel 16` gives 153.1.

A repeat of the 8-client row with a corrected clock gives 112.5 and 112.3
against 111.4, and a median time to first token of 0.94 and 0.93 against
1.05 s.

24 requests with 4,802 prompt tokens (median) and 256 output tokens:

| Client cap | Automatic | Fixed `--parallel` | Ratio | Median token gap, automatic / fixed |
|---:|---:|---:|---:|---:|
| 4 | 14.3, 14.4 | 14.4 (4) | 1.00 | 85, 93 / 93 ms |
| 8 | 15.1, 15.1 | 15.2 (8) | 0.99 | 96, 93 / 93 ms |
| 16 | 15.3, 15.3 | 15.3 (16) | 1.00 | 140, 140 / 140 ms |

At 16 long clients the automatic plan misses the target of 100 ms. The
8-client row shows that about 99 % of the speed is possible at 93 ms.
The last section on pausing prompt rows closes this gap.

The mixed load has 64 requests with 256 output tokens each. 62 prompts are
short and two are long, up to 9,622 tokens. It ran after the prompt pauses
described below were added.

| Client cap | Automatic | Best fixed `--parallel` | Ratio | Median token gap, automatic / fixed |
|---:|---:|---:|---:|---:|
| 4 | 60.3, 60.4 | 61.0 (4) | 0.99 | 57 / 56 ms |
| 8 | 79.3, 79.4 | 80.2 (8) | 0.99 | 85 / 82 ms |
| 16 | 90.4, 90.3 | 91.5 (16) | 0.99 | 89 / 89 ms |
| 64 | 90.1, 90.2 | 96.9 (64) | 0.93 | 89 / 312 ms |

As with short requests, 64 slots are faster only at a gap far above 100 ms.

### A slow timing that blocked admission

Before the fix below, the 16-client row read 14.4 and 14.3 tokens/s against
15.3, with gaps of 82 and 74 ms. The server stores the step times that it
observes per batch width. One entry said 89.1 ms for five streams, next to
50.7 ms for four and 59.2 ms for eight. Metal tests of another program had
overlapped an earlier run, which probably caused it.

The entry refused the fifth stream, because five streams looked slower in
total than four. The batch then never reached five streams at that context
length, so nothing corrected the entry, and a restart loaded it again. The
gap of 74 ms was a side effect of the lost concurrency.

Now a stored timing that refuses a request which the calibration would admit
is dropped after 30 seconds and measured again. If it is slow again, the
wait doubles, up to an hour. Both automatic runs in the table started from
the bad entry.

### Full context

Three concurrent requests fill the context that gollama plans by default. The
prompts run one after the other, so the times are those at which each request
finished. Pageouts and swapouts are system-wide counters, and other programs
ran on the machine. The target is zero pageouts, which no run met.

| Model (M2 Pro, 32 GiB) | Prompt tokens each | Finished after | Pageouts | Swapouts |
|---|---:|---:|---:|---:|
| Qwen3-8B | 40,928 | 309, 621, 933 s | 9 | 0 |
| Qwen2.5-Coder-7B | 32,736 | 164, 329, 494 s | 11 | 0 |
| Qwen3.5-9B | 262,112 | 2,558, 5,118, 7,679 s | 135 | 0 |
| Qwen3.6-35B-A3B | 87,584 | 383, 764, 1,145 s | 196 | 0 |
| granite-4.2-3b | 131,040 | 1,077, 2,163, 3,253 s | 2 | 0 |
| Phi-4-mini | 131,040 | 1,564, 3,132, 4,704 s | 142 | 17,700 |
| Qwen3.8-27B | 42,368 | 553, 1,107, 1,660 s | 5,249 | 5,594 |
| Qwen3-4B, first run | 149,920 | 3,027 s, two failed after about 3,817 s | 316 | 792,318 |
| Qwen3-4B, second run | 140,096 | 2,746, 5,460, 8,157 s | not recorded | 55,992 |

The check found three errors, all fixed:

- The server refused prompts above 1 MiB of JSON.
- `--timeout` ended every response after one hour, even while it waited or
  streamed. The first run on Qwen3.5-9B lost two requests that way. The table
  shows the run after the fix.
- A macOS memory warning pauses the growth of the KV pool. With one running
  request the scheduler failed it at once instead of waiting.

The third error may explain the failed requests on Qwen3-4B, but that is not
proven, because the first run did not record the error text. In the second run
free memory was down to 0.1 GiB after 28 minutes, and macOS raised the warning
nine times. The log samples the level every ten seconds, and each warning was
gone in the next sample. All requests finished, without the fix.

Qwen3-4B has 2.3 GiB of weights and a trained context of 262,144 tokens, so
the KV pool takes what is left: 19 to 21 GiB, nearly all memory that was
available at the start. Programs that need memory later then compete with it.
`--ctx-size` or `--fit-target` leaves more room.

A larger memory margin does not reach zero. We measured the counters with the
GPU idle, then ran Qwen3.8-27B with two values of `--fit-target`, once each:

| Arm | Prompt tokens each | Finished after | Pageouts | Per minute | Swapouts |
|---|---:|---:|---:|---:|---:|
| Idle, no model | – | 600 s | 0 | 0 | 0 |
| 3 GiB margin | 31,712 | 405, 789, 1,174 s | 34 | 1.7 | 0 |
| 1 GiB margin (default) | 77,184 | 1,260, 2,499, 3,738 s | 121 | 1.9 | 0 |

All requests finished, and every sample showed the normal memory pressure
level. Pageouts appeared only under load, at about the same rate with both
margins. The 121 pages are 1.9 MiB in 62 minutes. The 3 GiB margin cut the
planned context from 77,216 to 31,744 tokens, so the default stays at 1 GiB.
The 5,594 swapouts of the earlier run on this model did not come back. That
run planned a shorter context, and we did not find the cause.

### Memory projection

`TestMappedMetalMemoryProfile` ran on the merged code with all local
checkpoints that it covers. The projected Metal allocation differs from the
real one by at most 1.84 % (DeepSeek-V2-Lite). The second largest difference
is 0.41 %. The limit is 5 %.

### Pausing prompt rows when decoding misses its target

A decode step that also reads 31 prompt rows takes more than 100 ms on
Qwen3.5-9B. With 16 long clients some prompt is always waiting, so nearly
every step was that slow. We tried three rules on the automatic plan. All
rows come from interleaved runs of the loads above.

1. **Admission.** Admit no request while the smoothed step time exceeds
   100 ms. Rejected: prompts that are already admitted keep every step slow.
2. **Smoothed step time.** Skip prompt rows in every second step while the
   smoothed step time exceeds 100 ms. Rejected: it also slowed short bursts
   that met the target on average.
3. **Time credit.** Each decode step earns 100 ms and pays its own duration.
   The credit starts at two seconds, which is also its limit. While it is
   negative, every second step skips the prompt rows. Shipped.

| Load | Rule | Tokens/s | Median token gap | Median first token |
|---|---|---:|---:|---:|
| 16 long clients | none | 15.3 | 140 ms | 217–218 s |
| | admission | 15.2, 15.2 | 132, 131 ms | 217 s |
| | smoothed | 15.0, 15.0 | 98, 98 ms | 218 s |
| | credit | 15.1, 15.1 | 100, 100 ms | 217–218 s |
| 16 short clients | none | 147.3–147.7 | 87–88 ms | 5.1–5.4 s |
| | admission | 146.6, 146.0 | 86, 86 ms | 5.8, 5.9 s |
| | smoothed | 142.5, 143.2 | 85, 85 ms | 6.4, 6.4 s |
| | credit | 147.2, 147.4 | 87, 88 ms | 5.4, 5.4 s |
| 8 long clients | none | 15.2 | 93–94 ms | 106–107 s |
| | admission | 15.1, 15.1 | 95, 95 ms | 107 s |
| | smoothed | 14.8, 14.8 | 93, 91 ms | 110, 111 s |
| | credit | 14.9, 14.9 | 96, 98 ms | 109, 111 s |

At 16 long clients the credit keeps 98.7 % of the speed and meets the
target. At 8 long clients it costs 2 % and gains nothing. The target follows
`--min-stream-tps` (10 by default). It is off with an explicit `--parallel`
and in the latency profile, whose floor is close to a lone stream.

### Testing intermediate widths on the 64-client trace (#1928)

On d7f75db30, Go 1.27.5, M2 Pro (19 GPU cores, 32 GiB), use the
Step 0 Qwen3.5-9B checkpoint with SHA-256 starting `03b74727a860`.
Use the #1926 short workload, Transformers 5.14.1, thinking disabled,
64 clients and requests, 32 Poisson arrivals/s, seed 1867, four warmup
outputs, automatic planning except for the indicated overrides. Start
each arm below 5% GPU utilization. Every request had 128 prompt and
256 output tokens, with median prompt reuse of 108. Each row represents
one launch in order. ITL is the median of per-stream median token gaps.

| Slots | Output tok/s | ITL ms | Median first token s |
|---|---:|---:|---:|
| Fresh auto (16) | 206.05 | 72.47 | 21.09 |
| 64 | 246.08 | 236.30 | 3.81 |
| 20 | 179.47 | 97.26 | 27.14 |
| 16 | 206.54 | 72.53 | 20.90 |
| 24 | 217.90 | 99.54 | 26.85 |
| Cached auto (16) | 206.51 | 72.50 | 20.93 |

At 20 slots, 11 of 91 one-second samples showed only four requests
running after the first 60 finished. At 24 slots the final group fills
16 slots. Check the last group before extrapolating from steady-state
kernel speed. Neither width reaches 95% of the fixed 64 rate (233.78
tok/s). The measured 16 to 17 transition (73.58 to 80.71 ms at 512 KV
tokens per stream) also fails the incremental throughput requirement.

The profiling recorder attributed 44.46 ms of an 86.95 ms 16-stream
step to Q4_K short projections. Profiling serializes work. Across four
alternating sweeps of 4096×4096, 12288×4096 and 4096×12288 projections at
8, 16, 17, 20, 24 and 32 rows, no candidate improved the median 16-row
time by even 1%. We tested moving the byte-position factor into the
scale, paired header loads, advancing the packed input pointer, unpacking
four scale pairs together and unrolling two blocks. Checking output hashes
at 17 rows caught a prototype that lost the prefix for the trailing row.
All five corrected variants matched the control. None shipped.

### Avoiding a duplicate Metal buffer clear (#1928)

The calibrated server reserved 16 slots and the calibration-off server
reserved four. Qwen3.5-9B needs 50.25 MiB of recurrent state per slot.
The extra 603 MiB made a second CPU write to each page visible in startup
timing. [Metal's length-based allocator](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28length%3Aoptions%3A%29?language=objc)
already returns zeroed buffers. This guarantee applies to fresh device
allocations. Continue resetting reused sequence state.

Compare d7f75db30 and the allocation change on the same host and checkpoint.
Time process launch through a successful loopback GET /props, polling every
2 ms. Use four blocks of parent, candidate, candidate, parent with
`--calibrate off -c 32768 --no-mmproj --spec-type none` and fixed `-np`.
Medians include the first launch of each binary.

| Slots | Parent ms | Candidate ms | Reduction |
|---:|---:|---:|---:|
| 16 | 363.25 | 323.90 | 10.8% |
| 64 | 548.69 | 391.56 | 28.6% |

Repeat the 64-slot comparison with a barrier releasing 64 loopback
clients after readiness. Each sends four tokens (10 + client index,
51, 60, 98) to `/completion` and requests two greedy tokens with EOS
ignored. From process launch through the last response the median fell
from 1895.03 to 1715.84 ms. Across 16 launches all 1024 responses
matched the corresponding first parent token IDs.

For each build, alternate cached, off, off, cached three times using the
default planner. Median cached and off times were 368.92 and 312.64 ms
before, 329.31 and 314.41 ms after. The difference fell from 56.28 to
14.90 ms. This includes the different slot counts. Fresh calibration
took 17.801 seconds on the candidate. All six cached launches selected
16 slots, 262144 context, 275232 shared KV tokens and 512/31 prompt rows.
The parent cache had prior serving observations. The fixed-slot experiment
isolates allocation time from these planner differences.

For 16, 17 and 24 streams, the hashes of 40 greedy decode steps and
the final FP32 logits matched the parent after 32 prompt tokens per
stream. Test fresh allocations directly with
`go test ./backend/metal -run 'FreshMetalBuffers|ZeroBufferReleaseWithinScope' -count=5`.

## MLX tokenizer conversion and startup cache costs

Compare `70d84455b` and the revised tokenizer loader on a 19-core
M2 Pro with 32 GiB and Go 1.27.5. Measure the local calibration
lookup separately from preparing the tokenizer. With a valid saved
one-stream record and a fixed host description, time
`makeCalibrationKey`, cache path derivation and `readCalibration`
together. This includes the MLX fingerprint. Use ten calls per
checkpoint and build. Median times were 13.1 and 13.2 ms on
Qwen3.5-9B-4bit, 12.5 and 12.5 ms on Qwen3.6-35B-A3B-4bit.
Every sample was under 18 ms. This isolates the cache operations
in the 50 ms target from hardware probing and memory planning.

Both local checkpoints have a 19,989,343-byte tokenizer.json and
produced the same metadata digest. They exercise one tokenizer
layout. Time conversion from in-memory JSON separately from loading
weights and building runtime BPE indexes.

```sh
GOAI_BENCH_TOKENIZER_JSON="$MODEL35/tokenizer.json" CGO_ENABLED=0 go test ./nlp -run '^$' -bench '^BenchmarkBPEGGUFMetadataFromJSON$' -benchmem -benchtime=5x -count=3
```

Run the benchmark with the same test source on parent and revision,
then in reverse order. Medians over six measurements per build follow.

| Conversion | Parent | Revised |
| --- | ---: | ---: |
| Time | 451.7 ms | 177.7 ms |
| Bytes allocated | 302,754,275 | 119,683,741 |
| Allocations | 4,043,809 | 1,896,868 |

The old converter built a complete tokenizer to identify the preset
and vocabulary size, then parsed the same JSON and merge rules again.
Share validation and preset recognition between callers. Skip the
failed string-array decode for pair arrays. Generate padding only for
undefined IDs. With a vocabulary size of 248320, SHA-256 of the entire
JSON-serialized metadata map matched across both builds for both files.
Check both merge formats, duplicates, sparse IDs, explicit empty tokens,
added-token overrides and malformed inputs in the package tests.

### Launch to first text

Build Metal-enabled CLI binaries. Use one process at a time in order
parent, revision, revision, parent, revision, parent, parent, revision.
Set one slot, context 2048, calibration off, no prompt reuse, no
projector and speculation off. Keep normal warmup. Poll the health
endpoint every 10 ms and immediately request eight greedy tokens
from the 74-token Branch 0 report. Measure from before launching
the server. Include the first process in each median. Filesystem
caches were not flushed.

| Model | Ready ms, parent / revised | First text ms, parent / revised |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B-4bit, four-layer extract | 1251 / 1002 | 1290 / 1040 |
| Qwen3.5-9B-4bit, full | 2525 / 2249 | 2786 / 2509 |

All eight responses per checkpoint matched by text digest. These are
startup gains. The loader runs once per process, so the results do
not imply faster steady-state token generation.

## Qwen3.5 Q4_K_M prompt reuse

Compare `126cae64d` on a 19-core M2 Pro with Go 1.27.5. All three
Qwen3.5 Q4_K_M files include one trailing prediction block, even
the 9B file without MTP in its filename. Compare the planner's
`block_count` with the generation layers in `nlp/quant_qwen35_gguf.go`.
Subtract `nextn_predict_layers` before verifying every generation
gate. Reject missing or mixed gates. The automatic replay policy
also needs a measured layout and enough available memory. It keeps
the existing exclusions for active drafts and explicit KV sizes.

Both builds selected 16 slots with 262144 tokens per request.
The 4B and 9B checkpoints each need 50.25 MiB per recurrent
snapshot despite their different embedding widths. The 0.8B model
needs 19.27 MiB. At full occupancy the ordinary 256 MiB allowance
holds five or thirteen states respectively. With automatic sizing
the server can reserve 256 MiB and borrow up to 548 or 52.25 MiB
respectively from uncommitted KV. A growing context can reclaim it.

Repeat the [dense occupancy sweep](perf-notes-omlx.md#dense-replay-capacity-at-full-occupancy)
on 9B. Use the same seed formula on 4B and 0.8B with two rounds
of 16 clients at 64 then 128 tokens. Use fresh automatic calibration
per launch, reverse the second pair of launches and compare every
eight-token greedy response. Time from the earliest request until
the last client receives text and until all finish. Count hits by
nonzero cached tokens. Medians in milliseconds at 16 clients follow.

| Model | Stage | Everyone has text | All finished | Hits |
| --- | --- | ---: | ---: | ---: |
| 0.8B | New | 512.7 → 493.6 | 597.4 → 579.4 | 0 → 0 of 64 |
| 0.8B | Repeat | 129.4 → 24.3 | 215.2 → 114.8 | 52 → 64 of 64 |
| 0.8B | Extend | 165.0 → 58.6 | 252.3 → 149.0 | 52 → 64 of 64 |
| 4B | New | 2754.2 → 2780.6 | 2967.0 → 3019.9 | 0 → 0 of 64 |
| 4B | Repeat | 2009.9 → 65.8 | 2268.9 → 388.9 | 18 → 64 of 64 |
| 4B | Extend | 2116.7 → 213.0 | 2413.9 → 536.1 | 20 → 64 of 64 |
| 9B | New | 11762.7 → 11760.0 | 12079.3 → 12076.5 | 0 → 0 of 96 |
| 9B | Repeat | 8051.8 → 93.8 | 8475.0 → 605.8 | 30 → 94 of 96 |
| 9B | Extend | 8534.1 → 333.3 | 8904.3 → 844.8 | 30 → 96 of 96 |

At eight clients on 9B, one extension missed in the revised build.
Median time until everyone received text rose from 208 to 494 ms
across just two bursts. At twelve clients repeat time fell from
1523 to 85 ms and extension time from 1865 to 270 ms. Expect the
largest benefit when idle slots cannot cover missing snapshots.
Cold time showed no consistent improvement.

The 0.8B and 4B runs matched the original build on all 384 responses.
On 9B, four of 408 responses changed, including two on cold prompts.
Run llama-server `bb4caa754` once per file with identical IDs,
`-np 16 -c 16384 -ngl 999 -fa on` and eight greedy outputs. Compare
each GoAI launch against the corresponding peer responses. On 9B,
agreement increased from 391 to 395 of 408, including all four
changes. At 16 clients the peer took 14261, 533 and 918 ms on new,
repeated and extended prompts respectively. This comparison uses
one peer launch and a smaller peer context pool.

Both builds agreed with llama.cpp on 94 of 96 responses per 4B
launch and 82 of 96 per 0.8B launch. These text comparisons cannot
establish numerical equivalence. To isolate the effect of returning
memory, commit all remaining KV pages between prefill and decode,
then compare every score with a second pass starting with the full
pool committed. All 48 active score vectors matched exactly across
the three files. Run once per checkpoint.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KReplayReturnsKVSpace$' -count=1 -v
```

## Staggered prompt reuse

Compare `18e3e13a9` on a 19-core M2 Pro with Go 1.27.5. The
[full occupancy sweep](#qwen35-q4_k_m-prompt-reuse) populated all
slots at once. Vary the number of simultaneous requests during
population separately from the number during replay. With 16
clients, the same working set can fit during concurrent prefill
and still lose snapshots if admissions are spread out.

On the first Qwen3.5-9B Q4_K_M trial, submitting 16 distinct
128-token prompts serially left only seven hits on a simultaneous
repeat. The decoder counted active requests when deciding to use
the planned snapshot allowance beyond 256 MiB. It could consume
spare slots to hold replays even with enough memory to keep the
replay and continuation together.

Repeat with 128, 129, 256 and 257 tokens in that order. Keep the
decoder alive between rounds. The snapshot precedes the final
sampling token, so 129 and 257 put it on a complete 32-token page.
A first revision that counted only private replays restored all
16 prompts at 128 and 256, but only two at 129 and 257. Count
completed prompt checkpoints in the page cache as well. If a
slot still has a private buffer from an invalidated prompt, reuse
it before moving an aligned snapshot to an idle slot. The existing
reservation, KV growth limits and memory pressure checks still
apply. Staggered traffic can now use more of the planned memory.

Use the [dense occupancy protocol](perf-notes-omlx.md#dense-replay-capacity-at-full-occupancy)
with the four lengths above. In each round wait for each of the
16 original requests to finish before sending the next. Release
the repeats together at a barrier, then do the same for five-token
extensions. Compare two launches per build in opposite orders
with fresh calibration. Measure all eight greedy output tokens.

Both Qwen3.5 Q4_K_M models selected 16 slots and a 262144-token
per-request context. Medians in milliseconds from the first request
of each stage over eight rounds per model. The first stage includes
the wait for earlier serial requests. Hits count requests reporting
cached tokens.

| Model | Stage | Everyone has text | All finished | Hits out of 128 |
| --- | --- | ---: | ---: | ---: |
| 4B | Serial fill | 7480.4 → 7487.5 | 7546.1 → 7552.7 | 0 → 0 |
| 4B | Repeat | 2499.0 → 71.8 | 2739.2 → 397.7 | 56 → 128 |
| 4B | Extend | 217.7 → 215.3 | 543.9 → 541.1 | 128 → 128 |
| 9B | Serial fill | 11825.4 → 11808.6 | 11934.6 → 11917.8 | 0 → 0 |
| 9B | Repeat | 4368.8 → 98.4 | 4786.9 → 606.6 | 54 → 128 |
| 9B | Extend | 333.3 → 331.3 | 842.6 → 837.9 | 128 → 128 |

All 768 paired response hashes matched. For the page-aligned
snapshots alone, each model improved from 8 to 64 hits out of 64.
The repeat itself repopulates the cache in parallel, which explains
why the following extensions already hit in both builds.

One 9B run of llama-server `bb4caa754` with the same IDs and
`-np 16 -c 16384 -ngl 999 -fa on` took 447.8 ms to first text
for everyone on repeats, with 64 hits. Both GoAI builds agreed
with it on 190 of 192 texts. The peer used a smaller pool. This
single run gives a directional comparison.

Check mixed private and shared ownership and pressure fallback with
`TestStaggeredReplayGrowth`. Use disjoint initial prompts and assert
zero hits before inserting any rows. For example, with 16 clients and
a stride of 100 tokens between seeds, advancing the next round by
1000 accidentally reuses six histories. Verify 63 and 64 restored
rows per client with the real model, then force KV growth separately.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4K(StaggeredReplays|ReplayReturnsKVSpace)$' -count=1 -v
```

## Keeping a branch point and a final prompt

Compare `66105d469` on a 19-core M2 Pro with Go 1.27.5 and
Qwen3.5-4B-MTP-Q4_K_M.gguf. Repeat the [staggered protocol](#staggered-prompt-reuse)
with 512, 513, 544 and 545 input tokens. Cycle the source IDs
enough times to reach each length. Keep one server for all four
rounds. For prompts ending after the first 512-token checkpoint,
a final snapshot and a full page can compete for storage. Count
a full repeat only if the server restores at least the original
length minus the sampling token.

Trace the checkpoint kinds after saving each final state. In one
control launch the 512-token round's extensions left 15 intermediate
states and one private replay. In the next round, saving the new
prompts in spare slots displaced histories still needed for replay.

### Change the suffix to test for regressions

In a separate launch, run rounds of 544 and 545 tokens. After the
serial fill change token 513 to 10000 plus the zero-based client
index. Keep that change when extending the prompt. A run that
prioritized only final states restored all 64 exact repeats in the
first sweep but missed all 32 branches here. It took 13943 ms to
reach everyone in the second branch round versus 911 ms before.

Allow a second state per stream only in automatically sized dense
replay plans when both fit the cache and memory budget. At 16
streams, the 4B snapshot ceiling rises from 804 to 1608 MiB.
The fixed reservation remains 256 MiB. The rest comes from
uncommitted KV slabs. Under pressure the server can lose these
snapshots. Explicit pool sizes and single-checkpoint limits do
not opt into this larger allowance.

Increasing the limit alone still lost every second-round branch.
The first round promoted all 16 intermediate snapshots to branch
checkpoints on reuse. A page with no remaining slot reference
can now supply a buffer before the decoder sacrifices a current
history. Exclude shared headers and explicitly queued branches
from this preference. An older detached branch can require more
work on a later visit.

### Measurements

Reverse launch order in the second pair for each sweep. Each
launch selected 16 slots and 262144 tokens per request. Times
are medians in milliseconds until everyone received first text
and until all eight-token greedy responses finished. For branches
count restoration of the shared 512 tokens.

| Stage | Everyone has text | All finished | Full hits |
| --- | ---: | ---: | ---: |
| Serial fill | 15178.8 → 15182.0 | 15246.0 → 15248.9 | 0 → 0 of 128 |
| Exact repeat | 4461.9 → 74.4 | 4745.2 → 412.3 | 54 → 128 of 128 |
| Extend by five | 852.1 → 235.8 | 1089.0 → 573.7 | 122 → 128 of 128 |
| Branch at 513 of 544 | 11562.6 → 983.4 | 11773.1 → 1321.6 | 6 → 32 of 32 |
| Branch at 513 of 545 | 911.0 → 916.2 | 1249.1 → 1254.6 | 32 → 32 of 32 |

The largest gains depend on earlier misses. At 512 inputs both
builds restored every repeat. Extensions at that length went from
251 to 268 ms. The two builds agreed on all 192 branch-sweep texts
and 380 of 384 main-sweep texts. All four differences were 544-token
extensions. Compare both main-sweep launches to a single llama-server
`bb4caa754` launch with the same IDs and
`-np 16 -c 16384 -ngl 999 -fa on`. Of the four differences, two
matched the new build, one matched the parent and one matched
neither. Overall agreement moved from 365 to 366 of 384.
The peer used a smaller pool. Its median time to first text for
everyone was 325 ms on repeats and 659 ms on extensions.

Run `TestDetachedReplay` to distinguish promoted page hits from
queued branches. With both snapshots present for each of 16
live requests, commit the full KV pool before decode. The decoder
kept five of 32 snapshots. Every vocabulary score matched a second
pass starting with the entire pool committed.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KTailsReturnKVSpace$' -count=1 -v
```

## Checkpoint competition across chunks

Compare `23d077f82` on a 19-core M2 Pro with Go 1.27.5 and
Qwen3.5-0.8B-MTP-Q4_K_M.gguf. Use the
[staggered protocol](#staggered-prompt-reuse) with 16 clients and
1024, 1056, 1568 and 2080 input tokens in order. Repeat the source
IDs as needed before slicing to length minus one. For each length
fill serially, repeat concurrently, then append five tokens and
submit concurrently again. Reverse launch order in the second pair.
A full hit restores the original length minus one sampling token.
A partial hit still requires prompt processing.

With 512-token checkpoint spacing a single slot can own several
intermediate snapshots. At 2080 inputs the last full page ends at
2048. A 1024-token checkpoint still counts as a cache hit but
leaves 1056 tokens to process. A count of nonzero hits hides
this difference.

In the existing two-state plans, traverse checkpoints from most
recently used to least recently used. A 16-bit mask records which
slots already have a newer intermediate snapshot. Prefer a detached
page as before, then reuse the least recently used surplus stop.
Keep explicitly queued branches, shared headers and the most recent
attached intermediate per owner out of this selection. The memory
ceiling stays at 616.5 MiB for this model at 16 slots.

Test edits in a separate process with the same fill pattern and
1056, 1568, 2080 and 2080 tokens. Change one token immediately
after the first 1024, 1536, 2048 and 1024 tokens respectively to
10000 plus the zero-based client index. Keep this edit during the
following five-token extension. The last two rounds separate a
late edit from an earlier edit at the same prompt length.

### Measured reuse and the cost of earlier edits

All runs selected 16 slots, 262144 tokens per request and 1024
prefill rows. Times are medians in milliseconds from the first
request in a stage until everyone has text and until all eight
greedy outputs finish. Serial fills include all preceding requests.
For an edit, a full hit restores the entire unchanged prefix. For
a repeat or extension, it restores the original prompt up to the
sampling token.

| Stage | Everyone has text | All finished | Full hits |
| --- | ---: | ---: | ---: |
| Serial fill | 6574 → 6578 | 6593 → 6598 | 0 → 0 of 128 |
| Repeat | 1525 → 31 | 1577 → 132 | 67 → 128 of 128 |
| Extend | 1597 → 74 | 1656 → 175 | 61 → 128 of 128 |
| Edit token 1025 of 1056 | 1737 → 238 | 1793 → 337 | 22 → 32 of 32 |
| Edit token 1537 of 1568 | 3129 → 247 | 3186 → 350 | 17 → 32 of 32 |
| Edit token 2049 of 2080 | 5581 → 256 | 5644 → 364 | 11 → 32 of 32 |
| Edit token 1025 of 2080 | 7795 → 9637 | 7865 → 9722 | 13 → 0 of 32 |

The new policy favors the most recent stop. All requests in the
last row lost the earlier position and needed fresh prefill.
The following extension improved from 4676 to 80 ms. Measure the
edit itself separately if users frequently rewrite earlier inputs.

All 768 paired texts matched across the two sweeps. Run the first
sweep once with llama-server `bb4caa754` at
`-np 16 -c 65536 -ngl 999 -fa on` on identical token IDs. It took
124 ms on repeats and 218 ms on extensions until everyone saw text.
Both GoAI builds agreed with the peer on 185 of 192 responses per
launch. This single comparison uses a smaller peer KV pool.

Check victim order and exclusions with `TestReplayVictimKeepsOneStopPerOwner`.
Fill three page checkpoints and a private tail per slot. Hold all
replayed sequences open while comparing complete scores to their
originals. Run once for each Qwen3.5 Q4_K_M checkpoint.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KMultiChunkReplays$' -count=1 -v
```

## Recovering midpoint edits

Reproduce the early-edit loss in the [preceding sweep](#checkpoint-competition-across-chunks)
against `f066d3d3d` on a 19-core M2 Pro with Go 1.27.5.
Keep the same Qwen3.5-0.8B-MTP-Q4_K_M.gguf, prompt IDs, 16 clients,
serial fills, concurrent repeats or edits and five-token extensions.
Use a fresh automatic calibration per launch and reverse launch
order in the second pair.

The previous two snapshots per stream held the final state and a
recent intermediate stop. A third can preserve the last scheduled
checkpoint at or before halfway. For a 2080-token prompt, exclude the
sampling token, halve the remaining 2079 rows and round down to a
multiple of the 512-row checkpoint interval. This keeps row 1024
without splitting a projection or changing the prefill schedule.
A queued branch or shared header takes priority. A prompt with
no saved stop at this position gains no midpoint.

The third state is optional. Its allowance must fit the configured
cache, per-slot checkpoint count, host budget and 2 GiB dense
replay ceiling. The 16-slot 0.8B ceiling grows from 616.5 to
924.75 MiB. The fixed reservation stays at 256 MiB. As KV slabs
grow, release midpoint snapshots before private replays. The
16-slot 4B and 9B layouts still fit only two states per stream.

### Results at 16 clients

Median milliseconds from the first request of a stage until all
clients saw text and until all eight greedy outputs finished.
The edit rows count hits reaching the entire unchanged prefix.
Repeats and extensions count restoration through the original
sampling boundary. Each edit row covers two bursts.

| Stage | Everyone has text | All finished | Full hits |
| --- | ---: | ---: | ---: |
| Serial fill | 6595 → 6589 | 6615 → 6608 | 0 → 0 of 128 |
| Repeat | 30.6 → 30.8 | 131.7 → 132.0 | 128 → 128 of 128 |
| Extend | 73.5 → 77.2 | 174.8 → 179.1 | 128 → 128 of 128 |
| Edit token 1025 of 1056 | 215 → 237 | 314 → 338 | 32 → 32 of 32 |
| Edit token 1537 of 1568 | 226 → 243 | 330 → 347 | 32 → 32 of 32 |
| Edit token 2049 of 2080 | 235 → 254 | 344 → 363 | 32 → 32 of 32 |
| Edit token 1025 of 2080 | 9518 → 5286 | 9608 → 5394 | 0 → 32 of 32 |

The midpoint recovered all 32 earlier edits. The final 1056 tokens
still needed processing. Late edits took 17–22 ms longer in this
sample despite unchanged hit counts. All 768 paired texts matched.

### Smaller stream count and memory pressure

Check Qwen3.5-4B-MTP-Q4_K_M.gguf at `-np 8 --calibrate off --spec-type none`
with automatic context and pool sizing. Use only the 2080-token
round, eight clients, round index zero and edit token 1025.
Reverse the launch order in a second pair. The allowance grew from
804 to 1206 MiB. Midpoint hits rose from zero to 14 of 16. Median
time until everyone saw text fell from 26127 to 15030 ms. The
following extension took 152 versus 163 ms. All 48 texts matched.

Run the following on each of the 0.8B, 4B and 9B Q4_K_M files.
The direct growth test configures three states for each of eight
slots independently of server defaults. Force the entire KV pool
to commit between prefill and decode. All 24 vocabulary vectors
matched a second pass starting with the pool fully committed.
The separate multi-chunk test checks 16 replays per file under
the original two-state allowance.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4K(MidpointsReturnKVSpace|MultiChunkReplays)$' -count=1 -v
```

## Midpoint selection under pressure

Compare `fe8034e45` with Qwen3.5-4B-MTP-Q4_K_M.gguf on the
19-core M2 Pro and Go 1.27.5. Reproduce the [eight-client edit](#smaller-stream-count-and-memory-pressure)
with automatic context and pool sizing, `-np 8 --calibrate off --spec-type none`.
In the same process, follow the 2080-token round with 3104 tokens
and change token 1537. Use the same seed formula, increasing the
round index by one and cycling the source IDs to fill each input.
Keep the edit for the five-token extension. Fill each round
serially, then issue the edits and extensions in separate concurrent
bursts. Generate eight greedy tokens per request. Reverse launch order in the second pair during development.
After the spare-slot change, repeat both revised launches and
compare them with the same two earlier controls.

Before timing, trace checkpoint positions and owners on release.
For the 2080-token input, a slot had saved both 512 and 1024 rows.
The eviction search protected the midpoint at 1024 but did not
recognize that it covered an earlier stop. Another client's private
state moved into a spare slot. Count the midpoint when checking
coverage while keeping it ineligible for replacement by this rule.

For the longer prompt, inspect the scheduler first. The five-state
selection budget included the private snapshot at 3103 and the full
page at 3072. It spread the remaining three across the five preceding
512-row stops, selecting 1024, 2048 and 2560. Row 1536 was already
a prefill boundary but was absent from the selection. In three-state
plans with no queued branch, use the midpoint in place of its own
interval's last stop. This trades the 2048 position for 1536.
Edits reaching row 2048 may consequently need more recomputation.
Prefill splits, checkpoint count and the 1206 MiB ceiling stay fixed.

Run `TestMidpointCheckpointCoverage`, `TestMidpointCoversEarlierStop`
and `TestMidpointPreservesCheckpointCount`. The latter compares
counts over 45,100 combinations of 1025 lengths, 11 capacities and
four checkpoint limits.

### Measured 4B results

Both builds used 512 prefill rows and 491520 shared KV tokens.
Times are medians in milliseconds until all clients saw text
and until all eight greedy outputs finished. Count an edit as
a full hit only when the decoder restores every unchanged token.
The two serial fills took 26.55 and 39.73 seconds on the parent,
26.52 and 39.69 on the revision.

| Changed token | Everyone has text | All finished | Full hits out of 16 |
| --- | ---: | ---: | ---: |
| 1025 of 2080 | 15085 → 13216 | 15222 → 13448 | 14 → 16 |
| 1537 of 3104 | 36409 → 20167 | 36636 → 20412 | 0 → 16 |

All 32 edited responses and 32 initial fills matched. One of the
32 extensions changed on the longer input. An instrumented run
changing selection alone recovered the longer midpoint but still
missed the first 2080-token request.

Test the displaced position separately. Start a fresh server with
3104 tokens at round index zero and edit token 2049. One run per
build took 38.26 seconds on the parent and 29.56 seconds with the
two checkpoint changes. Four of eight clients still restarted.
A spare slot can hold a recently parked intermediate snapshot.
In three-state plans prefer such a slot to an older complete
history when recycling, while protecting a unique shared header.
The resulting build took 20.19 seconds and restored 1536 tokens
for all eight requests. All 24 texts matched the parent. See
`TestMidpointPrefersSpareSlot` for the selection rules.

For an independent check, run the two-length sweep once with
llama-server `bb4caa754` and the same IDs at
`-np 8 -c 32768 -ngl 999 -fa on -b 512 -ub 512`. It took 33.49
and 49.72 seconds to first text for everyone on the two edits.
It reported zero cached tokens on both edits. Across the two GoAI
launches per build, agreement with that run was 93 of 96 texts
before and 92 of 96 after. The peer used a smaller pool. These
timings describe the tested reuse pattern and do not measure raw
prefill throughput.

## Qwen3.5 2B at the 16-stream boundary

Compare `4654ee964` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-2B-Q4_K_M.gguf, SHA-256
`aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`.
Its 24 generation layers have 2048 input and 6144 gate output
channels. The recurrent state is 19.27 MiB per stream. Enable the
[dense prompt arrival window](perf-notes-omlx.md#dense-prompt-arrival-window)
and automatic replay fitting for this layout. At 16 slots the
snapshot ceiling is 924.75 MiB, of which 256 MiB is reserved.

### Separate the timing model from the kernel

In a first test with only those two changes, all 416 repeated
requests hit the cache but median time until everyone saw text
was still 189 ms. After 32 decode samples, the wider batch could
miss the 1% incremental throughput threshold. Fifteen requests
finished before the last request started. Compare the measured
steps at 15 and 16 streams instead of assuming every cache hit
has low latency.

An experiment scaling the estimated width difference by the observed
speedup kept the last stream active in two launches. With the same
saved calibration and no previous online samples, however, median
repeat times were about 36 ms with and without that intervention.
The baseline could genuinely lose throughput at 16 streams. Keep
the admission rules unchanged.

Inspect the projections after concatenation. Each of 18 recurrent
layers combines two 16-output Q8_0 gates. The 2048 × 32 product
reaches the 65536-weight threshold for expansion at 16 input rows.
Use the direct gate kernel on M2 Pro from 16 through 256 rows.
Specialize the number of 32-weight blocks at pipeline creation,
with separate pipeline entries for 64 and 128 blocks. Check direct
against expanded output, guards and nearby unsupported shapes in
`TestQwenNarrowQ8Gate`.

Compare two builds with the same grouping and replay changes,
one with the old gate and one with the new gate. Set `-np 16
--calibrate off --spec-type none --no-mmproj`. Use the short
burst seed formula with 4 input and 64 greedy output tokens.
Run 15, 16, 16 and 15 clients per launch and reverse the second
launch pair. Estimate step time by subtracting time until all
clients have text from time until all finish and dividing by 63.
Aggregate output throughput includes prefill. The table shows
medians over four bursts per width and build.

| Clients | Estimated step (ms) | Aggregate tokens/s |
| ---: | ---: | ---: |
| 15 | 21.21 → 21.29 | 666.3 → 679.9 |
| 16 | 24.85 → 21.57 | 629.2 → 721.7 |

All 124 paired texts matched. The gain at 16 streams removed the
throughput drop without changing the configured floor.

### Fresh automatic launches on 2B

Repeat the [12–16 client protocol](perf-notes-omlx.md#client-and-row-sweep)
with automatic calibration in a new directory per launch. Use the
parent, revision, revision, parent order. Every server selected 16
slots, 262144 tokens per request and 753664 shared KV tokens. At
16 streams and 8192 live KV tokens, calibration measured 25.61 ms
on both parent launches and 22.46 and 22.38 ms on the revision.
The two revised calibrations took 18.55 and 17.62 seconds.

The table covers 28 bursts per build with 32–112 combined input
rows. Each request generated eight greedy tokens. Report medians
in milliseconds from the earliest submission. Count nonzero
cached tokens as a hit. For comparison run llama-server
`bb4caa754` once with identical IDs and
`-np 16 -c 8192 -ngl 999 -fa on`. The peer had a smaller pool
and reported only 88 hits out of 208 per warm stage.

| Stage | Everyone has text | All finished | Hits out of 416 | llama.cpp first text for all |
| --- | ---: | ---: | ---: | ---: |
| Cold | 109.4 → 57.5 | 260.5 → 208.9 | 0 → 0 | 174.0 |
| Repeat | 72.6 → 32.9 | 227.9 → 183.0 | 343 → 416 | 138.1 |
| Extend | 107.4 → 83.9 | 274.4 → 235.7 | 342 → 416 | 251.8 |

The timing gains include admission, grouping and reuse. Small
calibration differences can move an entire burst across the 1%
threshold, so use the fixed-width comparison to isolate the gate.
Solo cold completion was 84 ms in both builds. At eight clients
with eight tokens each, repeat time to first text for everyone
rose from 21.4 to 24.8 ms. At 16 clients with 128–256 combined
rows it fell from 226.0 to 33.0 ms.

Across all shapes two of 1932 paired responses differed, both
on three-token prompts. One matched the peer before the change
and one after. Both builds agreed with the peer on 1736 of 1932.
Run the seven 2B checks below for grouped and separate scoring,
replay and KV reclamation. All 378 distribution comparisons kept
their top token. Maximum total variation was 0.000980.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4K' -count=1 -v
go test ./backend/metal -run '^TestQwenNarrowQ8Gate$' -count=1
```

## Qwen3.8 27B recurrent projection

Check the stored type and the dimensions after loading. The local
Qwen3.5 4B MTP file uses float32 for its separate gates. The 27B
file in the table above has 48 recurrent layers with 5120 inputs
and 96 packed Q8_0 outputs each. On M2 Pro, reuse the direct gate
from 16 through 256 rows with 160 blocks per output. Key its pipeline
by shape so loading the 2B, 9B and 27B in one process preserves the
compiled loop bound. Keep the existing fallback for other shapes.

Trace dispatch from the recorder entry point. An experiment extending
the short matrix path for 5120 × 16384 above 64 rows gave essentially
the same time at 128 rows (4.62 and 4.67 ms). The earlier FP32 path
already accepts that projection. The 96-output gate falls below its
512-output minimum and otherwise expands the weights on every call.

Compare against `696ca8205` with Go 1.27.5 on the same M2 Pro.
Copy the benchmark file to the parent for the same harness. Alternate
parent, revision, revision, parent. Include recorder creation, command
submission and GPU completion in each resident product.

```sh
go test ./backend/metal -run '^TestQwenNarrowQ8Gate$' -count=1
go test ./backend/metal -run '^$' -bench '^BenchmarkMetalQ8Gate27B$' -benchtime=300ms
```

Median microseconds over two launches for each build follow.
The two 256-row measurements on the direct path were 556 and
298 µs. Treat the ratios as approximate.

| Rows | Parent | Direct |
| ---: | ---: | ---: |
| 16 | 763 | 277 |
| 32 | 805 | 298 |
| 64 | 901 | 294 |
| 96 | 892 | 313 |
| 128 | 812 | 344 |
| 192 | 842 | 380 |
| 256 | 849 | 427 |

### Single client with fresh calibration

Use the same launch order with isolated homes and
`--calibrate auto --no-mmproj`. Each plan selected one slot,
512 prefill rows and between 67,328 and 72,704 KV tokens.
Use the second token sequence from the short burst protocol
with leading token `1000 + 100 * requestIndex` (zero based).
Truncate the combined prompt to each length below and repeat
the sweep once per launch, continuing the index. Request eight
greedy tokens. All 48 paired responses matched and every prompt
had zero cached tokens. Report median milliseconds to first
nonempty text over four requests per length and build.

| Prompt tokens | Parent | Direct |
| ---: | ---: | ---: |
| 8 | 162.0 | 163.3 |
| 15 | 221.9 | 221.6 |
| 16 | 245.8 | 222.6 |
| 24 | 295.3 | 272.7 |
| 32 | 357.8 | 335.3 |
| 48 | 507.6 | 483.2 |
| 64 | 640.0 | 616.2 |
| 96 | 1066.8 | 1038.9 |
| 128 | 1373.9 | 1326.8 |
| 192 | 2007.4 | 1970.8 |
| 256 | 2693.3 | 2584.3 |
| 257 | 2619.0 | 2586.6 |

The server timings used the initial implementation with a separate
pipeline per width. The final implementation assigns those entries
in the shape selector. The microbenchmark above uses that revision.
The installed llama-server build `bb4caa754` stopped at load time
looking for `blk.0.ssm_beta.weight` in this packed checkpoint.
There is no peer timing for this file.

### Fixed slots on 27B

Repeat the 2B fixed-slot protocol with 16 greedy output tokens and
six bursts per launch. Use 15, 16, 16 and 15 clients with four
input tokens, then 16 clients with eight and sixteen input tokens.
Divide the interval after everyone has text by 15 to estimate step
time. Report medians in milliseconds over four bursts per build
for the first two rows and two for the others.

| Clients | Inputs each | Everyone has text | Estimated step | All finished |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 4 | 1119 → 1057 | 239.2 → 238.2 | 4698 → 4625 |
| 16 | 4 | 1266 → 1316 | 253.5 → 232.4 | 5079 → 4783 |
| 16 | 8 | 2174 → 2169 | 241.6 → 224.3 | 5798 → 5533 |
| 16 | 16 | 4051 → 3758 | 221.8 → 217.3 | 7377 → 7017 |

All 188 paired texts matched. The improvement in completion time
includes decode. At four input tokens and 16 clients, time until
everyone saw text rose by 50 ms. Burst arrival and grouping affect
that measurement.

## Short 2B bursts above 112 rows

Compare `8c3f05e23` on the same M2 Pro with Go 1.27.5. The existing
[dense arrival window](perf-notes-omlx.md#dense-prompt-arrival-window)
fits 16 seven-token prompts. One more token per client reduces the
estimated group size to 14. Even when all 16 arrive together the
112-row cap prevents a single scoring pass. Change both decisions
together. Estimate the batch from the first request, then check the
longest remaining input before scoring. Keep the token, scratch,
individual scoring and checkpoint limits.

For the measured 2B Q4_K layout, allow 9–16 requests of up to
16 remaining tokens to share up to 256 rows. Once two requests
are waiting, allow up to 3 ms from the first submission if the
estimated batch can hold more than eight. This can add 2.5 ms to
a smaller burst. A lone arrival after a quiet second still starts
immediately. A longer member restores the previous scoring budget.

### Screen across checkpoints

Use the fixed-slot 2B command above with eight greedy outputs.
Run 16 clients with 7, 8, 9, 10, 12, 14 and 16 input tokens each,
then repeat with fresh seeds. Use the same short burst ID formula.
Measure from first submission until every client sees text and
until all finish. Exclude the seven-token control from the timing
medians. Compare all 224 generated texts per launch pair. Reverse
the second pair on 4B. This exploratory build allowed wider groups
on each tested layout.

| Qwen3.5 | First text for all (ms) | All finished (ms) | Unequal texts | Changed top tokens in score test |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 116.3 → 67.3 | 190.4 → 158.5 | 0/224 | 2/376 |
| 2B | 236.7 → 137.9 | 347.1 → 289.2 | 0/224 | 0/376 |
| 4B | 541.4 → 333.5 | 753.7 → 653.5 | 4/448 | 1/376 |
| 9B | 869.2 → 523.9 | 1223.7 → 1025.7 | 1/224 | 0/376 |

Only 2B passed both screens. On 0.8B and 4B the exploratory
distribution test failed on the top token even though maximum
total variation was 0.001805 and 0.002322 respectively. Keep the
original paths for those models and 9B. Reproduce the 2B score
test with the command below. It compares grouped and restored
logits against separate prefill and decode, including unequal
lengths. All 376 top tokens agreed with maximum TV 0.000980.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KPromptPeers$' -v -count=1
go test -race ./nlp/gpu -run '^TestDense(PeerScoringLimits|BurstDeadline)$' -count=5
```

### Automatic 2B burst sweep

Repeat the dense arrival protocol with isolated homes and fresh
calibration, in parent, revision, revision, parent order. Each
launch selected 16 slots and 753,664 shared KV tokens. Run these
(client count, input tokens each) pairs twice per launch with
fresh IDs, exact repeats and five-token extensions.

```text
(8,16) (9,16) (12,12) (12,16) (16,7) (16,8)
(16,9) (16,10) (16,12) (16,14) (16,16) (16,17)
```

Include the nine shapes within the new window and above 112
aggregate rows in the medians below. Each stage has 36 bursts
and 516 requests per build. All cold prompts missed the cache.
Every repeat and extension reused a prefix.

| Stage | First text for all (ms) | All finished (ms) |
| --- | ---: | ---: |
| Cold | 178.6 → 151.6 | 320.3 → 301.6 |
| Repeat | 33.3 → 33.1 | 187.1 → 183.6 |
| Extend | 84.6 → 84.4 | 237.3 → 236.1 |

At 16 clients with ten input tokens, median cold first text for all
fell from 171.8 to 125.6 ms. Individual bursts varied. The first
revised launch took 126.6 ms on that shape and 223.7 ms on the
second sweep. The three controls in order of appearance took
121.1 → 109.5, 140.1 → 139.7 and 242.9 → 233.9 ms. Across all
shapes and stages all 2028 paired texts matched.

One llama-server `bb4caa754` launch with the same IDs and
`-np 16 -c 8192 -ngl 999 -fa on` took 332.7 ms to first text
for all and 860.1 ms to completion across 18 cold bursts.
The peer used a smaller pool. All requests fit and none reused
tokens on the cold stage. Comparing each GoAI launch against the
same peer run, both revisions matched 1894 of 2028 texts.

## Collecting peers before separate scoring

The [2B experiment](#short-2b-bursts-above-112-rows) changed two
decisions together. A server can also collect more arrivals while
keeping the existing score calculation. At 16 tokens per prompt,
the 112-row scoring budget stopped collection after seven arrivals.
The other nine requests could arrive during decode. With 16 slots
and a 256-row budget, all 16 prefixes of 15 tokens fit in one
prefill pass. The 16 final rows can share the next step.

In an exploratory build, use a 256-row estimate for collecting
dense Qwen3.5 Q4_K bursts on M2 Pro with more than eight slots
and a first prompt of at most 16 tokens. Keep the token and
prefill budgets. A second arrival
can extend the deadline from 500 µs to 3 ms after the first
submission. A burst that stays small can pay the extra 2.5 ms.
The 0.8B gate has 1024 inputs and no short tile. On the wider
layouts the 64-row mapped tile distinguishes Q4_K from IQ4_XS
and MLX4. Only 2B keeps joint scoring above 112 rows.

### Recover the unequal 9B decision

Start with the previous fixed-slot sweep's last burst, client
index four. The request starts with token 2304 followed by the
first 15 IDs of the third sequence. Capture all eight output
IDs using the native completion endpoint with `return_tokens`.

```text
input  2304 1662 37158 271 464 318 198 197 1 7066 1 198 197 39441 36176 1
output 198 197 69283 1 271 197 9458 877
```

Solo GoAI and llama-server `bb4caa754` agreed on these IDs.
Both fresh 16-client GoAI builds also agreed. Repeat after all
13 preceding bursts in order. The parent, collection alone and
collection plus wider scoring again chose those IDs. The text
hash matched the previous wider output. The earlier parent
difference did not reproduce on the native endpoint. A text
hash alone cannot identify the first differing token or its cause.

Across the preceding 13 bursts, exclude the two seven-token
controls. Median time until everyone saw text was 795.1 ms on
the parent, 546.4 ms with collection alone and 475.8 ms with
both changes. Keep the original scoring path on 9B, 4B and
0.8B given the earlier correctness results.

### Exploratory 16-slot collection benchmark

Compare `1b439e76b` on M2 Pro, Go 1.27.5. Run the fixed-slot
screen above in parent, revision, revision, parent order for
each file. Keep the 112-row scoring limit in both builds.
Use medians over 24 cold bursts per build with 128–256 combined
input rows. Include all 28 bursts in the text comparison.

| Model | First text for all (ms) | All finished (ms) | Seven-token control first text (ms) | Equal texts |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 117.5 → 81.8 | 186.3 → 171.1 | 53.0 → 60.6 | 448/448 |
| 4B | 587.5 → 358.3 | 801.8 → 680.9 | 222.7 → 292.1 | 448/448 |
| 9B | 881.5 → 532.8 | 1235.5 → 1032.3 | 347.8 → 350.5 | 447/448 |

The seven-token control has the same 16-peer target and deadline
in both builds. Four samples per build include the first burst on
each server. The 4B control varied by 69.4 ms between medians.

The one unequal pair was the 9B request above. With streaming
`/v1/completions`, the first parent launch reproduced the earlier
parent hash. The other parent launch and both revised launches
matched the solo output. This distinguishes variation between
parent runs from a consistent change in the generated text.

### Why the first collection rule was too broad

Repeat the [automatic 2B burst sweep](#automatic-2b-burst-sweep)
on the other three files. Compare both launch pairs individually.
For each unequal text, rerun the same input IDs alone through
GoAI and llama-server with 16 fixed slots, greedy decoding and
empty caches. Inspect the same input at different client counts.

On 9B the 16-token example above recurred in burst 13 (zero based)
with nine clients. Both parents matched the solo servers. Both
exploratory revisions produced the other text. On 4B the same
nine-client burst took 47.6 and 45.3 ms until everyone received
text on exact repeats with the parent, versus 271.2 and 271.6 ms
with the longer collection window. Every request hit the cache.
The other 4B repeat bursts with 12 or 16 clients were already slow
on both builds in that second sweep. A pooled median hid how few
bursts crossed the boundary.

### Require room for nine prompts

Keep the original estimate unless the scoring budget already fits
nine equal prompts and the slot, prefill and token limits allow
more than eight. With 112 rows the longest eligible first prompt
has 12 tokens. At 13 tokens only eight fit. At seven tokens the
old estimate already reaches 16 peers. This leaves an effective
range of 8–12 for the expanded collection target. The actual
scoring rules are unchanged. Test the deadlines under virtual
time, including a smaller token budget and an unsupported format.

```sh
go test -race ./nlp/gpu -run '^TestDense(Burst|PeerScoring)' -count=10
```

### Automatic results with the nine-prompt requirement

Use the same automatic sweep and launch order. Allow each pair
to share a calibration directory and record the actual selected
plan. All 4B and 9B runs used fresh calibration and 16 slots.
Include the 12-client burst of 12 tokens and the 16-client bursts
of 8, 9, 10 and 12 tokens. Report medians over 20 bursts per stage
and build. No cold request reused tokens. All 304 requests per
warm stage and build did.

| Model | Cold first text for all (ms) | Cold completion (ms) | Repeat first text (ms) | Extension first text (ms) |
| --- | ---: | ---: | ---: | ---: |
| 4B | 464.9 → 402.2 | 676.3 → 656.1 | 171.2 → 172.9 | 283.6 → 284.2 |
| 9B | 672.4 → 472.7 | 1061.0 → 953.5 | 89.7 → 90.0 | 309.8 → 309.9 |

All 1824 paired texts in these shapes matched across the three
stages. The nine-client 4B repeat took 45.8 and 45.1 ms on the
parent and 45.4 and 45.7 ms on the revision. Controls still
varied. At seven tokens and 16 clients, cold first text for all
on 4B moved from 309.9 to 399.9 ms over four samples per build
despite identical collection limits.

Including controls, 4055 of 4056 paired texts matched. The one
difference occurred on 9B at burst 22, client one (16 clients,
16 tokens each), outside the new window. The revised output in
one launch matched solo llama.cpp. Both parents and the other
revised launch matched solo GoAI. Both texts had also appeared
on the parent in the exploratory sweep.

Keep the 0.8B path unchanged. An experiment including its 1024-input
gate yielded different outputs in the affected shapes with
automatic plans of 29 versus 16 slots. These runs cannot isolate
the change. The final rule requires the 64-row mapped Q4_K tile.

### Fixed-slot boundary check

Repeat the 16-client fixed-slot protocol with lengths seven through
thirteen inclusive. For each file, take medians over the 20 bursts
per build in the 8–12 range. Include both controls in text checks.
The timing runs used the same collection rule on 4B and 9B as
the final build, before dropping 0.8B eligibility.

| Model | First text for all (ms) | All finished (ms) | 13-token control first text (ms) | Equal texts |
| --- | ---: | ---: | ---: | ---: |
| 4B | 502.5 → 323.7 | 727.2 → 641.9 | 655.8 → 654.4 | 448/448 |
| 9B | 816.9 → 493.0 | 1167.6 → 992.3 | 1067.7 → 1060.3 | 448/448 |

Replay the same boundary sweep once more on the final executable.
All 448 texts matched the first parent launch across both files.
First text for all took 323.6 ms on 4B and 492.0 ms on 9B in
the affected range.

## Two trailing rows on 2048-input projections

Compare `1e71be736` on a 19-core M2 Pro with Go 1.27.5. At ten
or eighteen rows the final eight-row tile has six empty positions.
The existing tail kernel can reuse decoded weights for two dot
products. Extend it to mapped Q4_K and Q6_K products with 2048
inputs and at least 4096 outputs in multiples of 256. At eighteen
rows this also reduces the packed activation request from 24 to
18 rows, or 96 to 72 KiB. Recorder scratch may already be larger.

### Screen the crossover

Rotate resident matrices as in the cold-weight test. Time nine
passes after warmup and divide GPU time by the number of matrices.
Use up to 32 matrices with a total of at most 268,435,456 weights.
Compare two process medians in each build, reversing the second
launch pair. At 2048 inputs, Q4_K with 4096, 6144 and 8192 outputs
took 12.9–14.3% less GPU time at ten and eighteen rows. Q6_K
with 4096 and 32768 outputs took 9.5–13.1% less.

A first version also included 2560 inputs. All greedy IDs matched
in the four-token 4B decode sweep, but the ten-row Q4_K projection
with 9216 outputs failed the float64 comparison on its last row.
Relative L2 error was 0.00000304 against a limit of 0.000001,
including when comparing the entire output row. Splitting the
sums by channel pair, band or vector component did not pass all
checks. Retain the matrix reduction at 2560 and verify its partial
tile exactly. Packing nine inputs into nine rows instead of sixteen
also slowed the 2560-to-9216 Q4_K projection by about 3.5%.

### Decode and first text

Use 24 slots, 512 positions per sequence and 8192 shared KV tokens.
At each width in 9, 10, 11, 17, 18, 19, start fresh sequences.
Prefill four IDs `1 + (13*j + 11*i) % 1024` for stream i and
position j, both zero based. Start greedy decode at `130 + i`.
Warm up four steps, time sixteen including ID capture and read the
next full logits. Run parent, revision, revision, parent. Report
median aggregate output tokens/s across two processes per build.

| Q4_K_M checkpoint | Ten streams | Eighteen streams |
| --- | ---: | ---: |
| Qwen3.5 2B | 499.48 → 521.64 | 667.68 → 704.42 |
| TinyLlama 1.1B Chat v1.0 | 932.41 → 980.76 | 1234.39 → 1286.19 |
| SmolLM2 1.7B Instruct | 610.87 → 634.66 | 808.61 → 840.06 |

All 10,080 paired token IDs matched, including warmup and repeated
runs. All final logits were finite. The four neighboring widths
matched bit for bit. In the retained ten- and eighteen-stream
dumps only the final two rows differed. Maximum relative L2
error was 0.001255 and all top tokens agreed. Ten streams still
produced fewer tokens/s than nine on each checkpoint. Keep the
admission policy unchanged.

For Qwen3.5 2B use the dense burst seed formula with a single
client, eight greedy outputs, isolated homes and fresh automatic
calibration. Sweep the same six lengths five times per launch
with fresh IDs. All four launches selected 16 slots. Median
milliseconds to first text for lengths 9–11 were 16.7 → 16.9,
19.4 → 18.4 and 19.2 → 19.1. At lengths 17–19 they were
21.7 → 21.6, 23.6 → 22.6 and 23.9 → 23.9. All 60 paired
texts matched. Completion at ten tokens moved from 84.3 to
83.6 ms and at eighteen from 88.8 to 87.9 ms.

### Repeat the paired timing check

Use the revised `short_prefill_test.go` on both builds. Each
benchmark iteration includes submission and GPU completion for
20 resident 2048-to-6144 products in a single command buffer with
the expanded-weight cache disabled. Use the same launch order.
Median milliseconds per iteration at ten and eighteen rows were
2.263 → 1.978 and 3.008 → 2.626 for Q4_K, and 2.428 → 2.231
and 3.166 → 2.862 for Q6_K. Neighboring widths varied by
up to 2.3% in either direction.

```sh
go test ./backend/metal -run '^$' -bench '^BenchmarkMappedProjectionTails$' -benchtime=300ms
go test ./backend/metal -run '^TestQwenProjectionTails$' -count=1 -v
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4K' -count=1 -v
```

## The ninth MLX4 stream after online calibration

Compare `851a6cac0` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-4bit. Repeat the [automatic MLX4 sweep](perf-notes-omlx.md#fresh-automatic-launches)
with a diagnostic build. Record the stream count, KV positions
and step duration at observation. At each rejection record the
two step estimates and sample counts in `onlineAdmission.admit`.

The plan selected 16 slots. The first rejection came at eight
active streams with 120 live positions and a 16-token candidate.
Both buckets had 32 samples. The estimates were 46.13 and
55.33 ms. The medians of actual steps were 45.98 and 54.43 ms,
or 174.0 and 165.4 aggregate tokens/s. All 257 policy rejections
in the trace were at eight streams. Sixteen active streams had
delivered 226.4 tokens/s, but admission checks adjacent widths.
A repeated prompt could recover its state and still wait for
another stream to finish. Keep the 1% minimum gain, per-stream
floor and online sampling rules unchanged.

### Reorder independent work inside the MLX4 kernel

At nine and ten rows, the shader computes one complete matrix
tile and one or two trailing dot products. The dot products
depend on the decoded weight but have no dependency on the
matrix accumulator. Issue them first, fold each lane's offset
into the trailing input pointer and advance the full tile's
packed input pointer once per block. Keep the original accumulation
order within every output. The 17- and 18-row paths already
schedule the trailing products first.

Screen alternatives with the same resident matrices and input IDs.
Check hashes before ranking timings. Moving just the dot product
earlier reduced the 4096-to-12288 nine-row projection by about 3%.
Advancing the activation pointer alone saved about 3%. Retest the
combination on the full model after restricting it to the intended
shapes. A variant that also changed high-nibble scaling produced
essentially the same nine-stream rate, so leave weight conversion
unchanged.

Use 16 slots, 2048 positions per slot and 32768 shared KV tokens.
Repeat the [four-token greedy protocol](#decode-and-first-text)
at 8, 9, 10, 11, 12 and 16 streams. Time sixteen steps after
four warmups and compare the next complete vocabulary logits.
The table reports median aggregate tokens/s from two launches
per build.

| Streams | Parent | Revised |
| ---: | ---: | ---: |
| 8 | 172.51 | 172.46 |
| 9 | 164.80 | 174.89 |
| 10 | 166.57 | 170.90 |
| 11 | 163.63 | 163.77 |
| 12 | 177.50 | 176.79 |
| 16 | 228.14 | 227.87 |

The ninth stream added 1.4% on the revision in this isolated
test. The tenth still reduced throughput. Online decisions depend
on the step samples in each session. All 2640 paired greedy IDs
and all final float32 logits matched bit for bit.

```sh
go test ./backend/metal -run '^TestMLX4(TailSchedule|ShortPrefill|SharedActivationPack)$' -count=1
go test ./backend/metal -run '^$' -bench '^BenchmarkMappedProjectionTails$/^MLX4$' -benchtime=300ms
```

For the projection benchmark, copy the revised benchmark file to
the parent. Each iteration submits five resident 4096-to-12288
MLX4 products together and waits for completion. Run parent,
revision, revision, parent. Median elapsed time per iteration
went from 1.624 to 1.522 ms at nine rows and 1.811 to 1.735 ms
at ten. The five control widths changed by at most 1.5%. The
tail test compares nine and ten rows with the same inputs in
the last nine or ten positions of a 17- or 18-row projection.
This checks two different packing layouts and guards the output.

### Replay the admission decision

Launch revision, parent, parent, revision with isolated homes and
fresh automatic calibration. All chose 16 slots. Use the same
12 shapes, seed formula, cold requests, repeats and five-token
extensions as the automatic burst sweep. Split the two sweeps
before aggregating the five shapes with 8–12 input tokens and
12 or 16 clients. Each cell gives median milliseconds over ten
bursts per build from first submission.

| Sweep | Stage | Everyone has text | All finished |
| --- | --- | ---: | ---: |
| First | Cold | 477.6 → 480.7 | 958.5 → 965.1 |
| First | Repeat | 88.9 → 89.0 | 583.0 → 583.1 |
| First | Extend | 311.1 → 311.3 | 806.4 → 806.1 |
| Second | Cold | 782.2 → 470.0 | 1104.9 → 943.4 |
| Second | Repeat | 434.2 → 89.0 | 755.9 → 583.5 |
| Second | Extend | 650.0 → 311.3 | 973.0 → 807.1 |

Every repeat and extension in the table reused tokens on both
builds. The gain includes scheduling. A 6% projection improvement
alone cannot explain a 345 ms reduction in repeat latency.

Extend the diagnostic run to four sweeps with new prompt IDs.
The revised build recorded 103 eight-stream and 87 nine-stream
steps. Median times were 45.97 and 51.02 ms, or 174.0 and
176.4 aggregate tokens/s. Two attempts still failed the 1%
check at eight streams. Repeat medians over five bursts per
sweep were 89.2, 89.6, 88.9 and 89.4 ms. Only ten steps ran
at ten streams, below the 32-sample threshold. A workload with
more requests at that width could encounter the next slowdown.

### Separate kernel parity from scheduling differences

Across the two uninstrumented launch pairs, 2025 of 2028 texts
matched including controls. Compare differing prompts with
float32 MLX-LM on the same weights. One parent launch matched
the reference for burst zero, client two. Both parents matched
it for burst 20, client seven. Both revised launches chose the
other text on each prompt.

To diagnose the differences, use the native token capture and
[paired decision replay](inference-correctness.md#score-the-first-differing-greedy-token).
With caching disabled, replay burst zero with 8, 4, 6, 7, 5 and
3 clients and burst 20 with 8, 9, 10, 12 and 16. Match decoded
text hashes to the automatic runs before scoring. The alternative
sequences first differed at outputs three and six. The selected
tokens ranked second, with respective gaps of 0.000750 and
0.004589 logits. Both builds reproduced the runner-up at eight
clients on the first input and sixteen on the second. Changing
batch membership can change a greedy decision even when a
fixed batch produces identical logits.

Run the real-model checks with the 9B MLX4 directory and
Qwen3.6-35B-A3B-4bit. All 602 dense vocabulary comparisons kept
their top token with maximum total variation 0.000888. The routed
checkpoint passed the merged expert tail test.

```sh
GOAI_TEST_MLX_QWEN35_9B="$MLX" GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^Test(DenseMLX(ShortPrompt|PromptPeers)|MLX4MergedExpertTail)$' -count=1 -v
```

## Ten-row MLX4 projection

Compare `a68b1521b` on a 19-core M2 Pro with Go 1.27.5 and
Qwen3.5-9B-4bit. The [nine-stream sweep](#the-ninth-mlx4-stream-after-online-calibration)
included only ten decode steps at width ten. To exercise that
admission decision, include ten clients in every round and run
past 32 observations per width.

### Shorten the inner loop

Use the existing two-row tail layout. Each SIMD group computes
eight full outputs across eight tokens and two trailing dot
products. The generic projection loop unrolled four 64-input
MLX4 groups together. For ten rows process one group at a time,
sharing one scale and bias across the two 32-input bands and
advancing the packed matrix, tail and weight pointers together.
The order of the products within a result stays the same.
The new loop runs only when the existing dispatcher selects an
MLX4 two-row tail beside one full tile and the output width
is a multiple of eight.

Screen candidates against preloaded rotating weights and reject
any output hash change. One experiment placed rounded activations
in the spare packing space as float32 to remove conversions from
the inner loop. At 4096 inputs and 12288 outputs this increased
ten-row GPU time by about 14%. Compare one and two quantization
groups per iteration in a full decoder as well. A two-group
prototype delivered 180.4 tokens/s at ten streams. Repeat the
comparison after integrating the selected loop and reusing the
existing tail accumulator.

### Four rounds under automatic admission

Start with isolated home directories and `--calibrate auto
--no-mmproj`. Use the short burst ID formula, eight-token inputs
and eight greedy output tokens. Run 8, 9, 10 and 16 clients in
that order four times per process. Continue the burst index across
rounds. For every burst request the cold prompt, an exact repeat
and a five-token extension. Launch revision, parent, parent,
revision. Keep the two pairs separate as well as reporting pooled
results. Both revisions and the first parent selected 16 slots.
The first parent had provisional calibration. The second parent
selected 18 slots.

Report median milliseconds from earliest submission over the
last two rounds of both launches per build. All 1032 paired
responses matched across the four rounds and all stages.

| Clients | Stage | Everyone has text | All finished | Hits per build |
| ---: | --- | ---: | ---: | ---: |
| 8 | Repeat | 60.0 → 59.4 | 382.4 → 380.8 | 32 → 32 |
| 9 | Repeat | 66.2 → 65.8 | 423.6 → 422.8 | 36 → 36 |
| 10 | Cold | 637.3 → 246.9 | 824.1 → 628.7 | 0 → 0 |
| 10 | Repeat | 461.1 → 70.2 | 647.5 → 450.2 | 38 → 40 |
| 10 | Extend | 585.5 → 208.6 | 772.3 → 589.9 | 40 → 40 |
| 16 | Cold | 765.9 → 390.1 | 1090.2 → 883.0 | 0 → 0 |
| 16 | Repeat | 606.2 → 88.9 | 938.4 → 582.5 | 43 → 64 |
| 16 | Extend | 824.6 → 311.4 | 1156.2 → 805.9 | 48 → 64 |

In the matched 16-slot pair, all 20 ten-client repeats and all
32 sixteen-client repeats in the final two rounds hit on both
builds. Time until everyone had text fell from 449.4 to 70.3 ms
and from 480.1 to 88.7 ms respectively. The other pair includes
different cache behavior. These are scheduling effects on this
workload. They do not predict the speedup of an isolated product.

### Isolate adjacent widths

The mixed workload alone cannot identify the first slow transition.
In a separate six-round diagnostic, the parent rejected requests
at eight streams before both nine- and ten-stream timings matured.
The revision recorded 132 ordinary decode steps each at eight,
nine and ten streams and accepted every admission check. At ten
clients the six repeat latencies ranged from 69.6 to 70.5 ms.
The earlier eight-stream limit can still recur with slower timings.

Repeat with only nine and ten clients alternating for four rounds.
At the first decision with both buckets mature, nine streams held
108 positions and the next request needed 13. The parent estimated
51.02 and 58.19 ms and rejected the tenth request. The revision
estimated 51.03 and 54.24 ms and accepted it. The respective
predicted aggregate gains were about −2.6% and +4.6%. The same
1% minimum, sample count and throughput floor applied to both.
The last two ten-client repeats took 447.8 and 448.7 ms until
everyone saw text on the parent and 70.5 and 70.3 ms on the
revision. No eleven-client timing bucket matured in this test.

### Validate the final shape guard

The automatic comparisons above used the candidate before
excluding incomplete output groups. At 4352 inputs and 1025
outputs that candidate took 55.0 µs versus 51.9 µs in the
rotating-weight test. With the original path restored, the
same control took 52.0 versus 52.1 µs. The final executable
repeated the four-round automatic trace with 16 slots and
matched all 516 parent texts. Ten-client repeat latency ranged
from 70.0 to 70.3 ms and sixteen-client repeats took 87.9–91.5 ms.

For fixed widths run revision, parent, parent, revision. Repeat
the preceding four-token greedy protocol using widths 8, 9, 10,
11, 12 and 16. The median at ten streams rose from 171.18 to
183.88 aggregate tokens/s. At nine it moved from 174.73 to
175.88 and at eleven from 163.09 to 163.73. The eleventh stream
still lowers throughput. All 2640 paired greedy IDs and all final
logits matched bit for bit.

For the projection sweep add widths 17 and 18 and omit 12.
Use 4096 inputs with 1024, 4096, 8192, 12288 and 32768 outputs,
the incomplete group above, and 12288 and 16384 inputs with
4096 outputs. All 56 output hashes matched on each pass. At
4096 inputs, the ten-row projection with 12288 outputs fell
from 308.6 to 282.4 µs. With 32768 outputs it fell from 778.6
to 701.1 µs. The two longer input widths changed by less than
0.5%. Check exact rounded weights with one-hot inputs at band
and group boundaries, including the final two channels.

```sh
go test ./backend/metal -run '^TestMLX4(TailSchedule|ShortPrefill|SharedActivationPack)$' -count=1
go test ./backend/metal -run '^$' -bench '^BenchmarkMappedProjectionTails$/^MLX4$' -benchtime=300ms
```

## Extending MLX4 beyond ten rows

Compare `bd04e6dd6` on a 19-core M2 Pro, Go 1.27.5, with
Qwen3.5-9B-4bit. The [ten-row experiment](#ten-row-mlx4-projection)
did not mature an eleven-stream timing bucket. Changing the sweep
to 10, 11, 12 and 16 clients exposes the next admission decision.

### Test the whole range in one build

One eight-token matrix tile leaves three active rows at eleven
streams. Computing two full tiles per 64-input quantization group
increased an exploratory eleven-stream run from 164 to 172
aggregate tokens/s. Ten streams were already above 180. Try
the same full tile with three trailing dot products instead.
Then remeasure twelve streams. Optimizing only eleven rows can
move the rejection to twelve.

For MLX4 projections with at least 4096 inputs, at least 1024
outputs and a complete final eight-output group, keep three or
four trailing rows in the adjacent packing slot. Accumulate
each pair of input channels with two vector multiply-adds.
Compiling a three-component accumulator separately yielded
about 188 tokens/s at eleven streams versus 182 with a padded
four-component accumulator in an early experiment. Use the same
64-input loop with a second matrix tile for the remaining rows
through sixteen. Preserve the matrix path for sliced remainders.
The extra three- and four-row pipeline entries have distinct
cache keys. Keep the existing admission and sampling rules.

### Four-round serving comparison

Use the preceding automatic protocol with eight input tokens,
eight greedy outputs, a barrier per burst, exact repeats and
five-token extensions. Each round visits 10, 11, 12 and 16
clients in order. Continue the burst index across four rounds.
Launch parent, revision, revision, parent with isolated homes.
Every plan chose 16 slots. The first revision was provisional.
Both parents and the other revision used fresh calibration.

Report median milliseconds from earliest submission for rounds
three and four, four bursts per build and cell. All cold requests
in the table missed the cache. Every repeat and extension reused
tokens. The 1176 paired response texts across all rounds matched.

| Clients | Stage | Everyone has text | All finished |
| --- | --- | ---: | ---: |
| 10 | Repeat | 69.5 → 69.8 | 449.6 → 450.1 |
| 11 | Cold | 683.4 → 276.9 | 891.2 → 686.9 |
| 11 | Repeat | 492.4 → 75.6 | 680.1 → 484.0 |
| 11 | Extend | 634.5 → 246.4 | 822.2 → 656.5 |
| 12 | Cold | 689.8 → 288.1 | 926.9 → 723.3 |
| 12 | Repeat | 487.7 → 79.4 | 723.8 → 515.0 |
| 12 | Extend | 655.2 → 250.2 | 892.6 → 686.5 |
| 16 | Cold | 777.7 → 384.7 | 1091.8 → 855.8 |
| 16 | Repeat | 504.7 → 85.2 | 821.3 → 558.0 |
| 16 | Extend | 730.8 → 310.2 | 1049.2 → 785.7 |

In the fresh-only pair the repeat medians until everyone saw
text were 477.7 → 75.6 ms at eleven clients, 487.1 → 79.7 ms
at twelve and 500.3 → 85.7 ms at sixteen. The baseline's first
eleven-client repeat was already under 85 ms in both launches.
The large difference appears after online timing updates.

### Fixed-width throughput and accuracy

Repeat the [four-token greedy protocol](#decode-and-first-text)
with 16 slots and 2048 positions per slot on the same checkpoint.
Run every width from ten through sixteen in order. Use the same
two launch pairs as above. Report median aggregate output tokens/s
over two processes per build.

| Streams | Parent | Revision |
| ---: | ---: | ---: |
| 10 | 183.29 | 183.40 |
| 11 | 163.51 | 188.14 |
| 12 | 176.49 | 194.11 |
| 13 | 189.94 | 199.46 |
| 14 | 202.65 | 212.75 |
| 15 | 215.30 | 225.34 |
| 16 | 227.82 | 238.45 |

All 3640 paired greedy IDs matched, including warmup, and all
final logits were finite. The final logits at ten and thirteen
through sixteen matched bit for bit. At eleven and twelve, the
last three and four rows respectively changed reduction order.
In the retained dumps those were the only rows that differed.
Maximum relative L2 error against the parent was 0.000947.
All top tokens agreed.

Alternate widths in `TestMLX4TailSchedule` to exercise pipeline
reuse. Compare full tiles and the incomplete output group fallback
exactly with a 24-row matrix projection. For each new dot row
use a float64 reference with the same half operands. Maximum
relative L2 error was 0.000000901 across 28 checks. One-hot inputs
select individual weights at group and band boundaries. Guard
rows check the last write. Run the existing 9B dense and 35B
routed checks. All 602 dense vocabulary comparisons kept their
top token with maximum total variation 0.000985. The routed
merged expert tail test also passed.

```sh
go test ./backend/metal -run '^TestMLX4(TailSchedule|ShortPrefill|SharedActivationPack)$' -count=1
GOAI_TEST_MLX_QWEN35_9B="$MLX" GOAI_TEST_MLX_QWEN36_35B="$MODEL35" go test ./nlp/gpu -run '^Test(DenseMLX(ShortPrompt|PromptPeers)|MLX4MergedExpertTail)$' -count=1 -v
```

### Warm the control pipelines

Use five rotating 4096-to-12288 MLX4 matrices per iteration.
Warm each width before starting the timer and copy the same
benchmark file to the parent. Run revision, parent, parent,
revision. An initial run without explicit warmup put 18 rows
at 2.405 → 2.688 ms and 19 at 3.015 → 2.712 ms. Remeasure both
controls since neither width uses this specialization.

| Rows | Parent ms | Revised ms |
| ---: | ---: | ---: |
| 10 | 1.600 | 1.601 |
| 11 | 2.005 | 1.678 |
| 12 | 2.019 | 1.792 |
| 13 | 2.018 | 1.929 |
| 16 | 2.022 | 1.932 |
| 17 | 2.198 | 2.196 |
| 18 | 2.404 | 2.403 |
| 19 | 2.712 | 2.708 |

In the same launch order, repeat the fixed-width decoder protocol
at 16–19 streams with 24 slots. The 18-stream median moved from
216.23 to 215.83 tokens/s. The initial 18-row regression did
not reproduce in either warm projections or model throughput.

```sh
go test ./backend/metal -run '^$' -bench '^BenchmarkMappedProjectionTails$/^MLX4$' -benchtime=500ms
```

### Trace all six transitions

Use one additional automatic diagnostic launch per build. Log
the estimated steps, sample counts and decision for each candidate
above ten streams. Repeat the serving protocol with all widths
from ten through sixteen in order. Both plans had 16 slots.
At the first mature ten-to-eleven decision, ten active sequences
had 120 positions and the candidate needed 13. The parent
estimated 54.54 and 67.16 ms, the revision 54.39 and 58.47 ms.
The parent rejected 247 attempts at ten active streams. The
revision admitted across all six transitions after their timing
buckets matured and recorded no rejections in this run.

One of 1092 paired diagnostic texts differed. Replay the extension
for burst 16, client zero, using the native token capture and
[paired reference check](inference-correctness.md#score-the-first-differing-greedy-token).
The parent matched float32 MLX-LM. The revised output selected
token 14791 at position six, second to token 279 by 0.002342
logits. Both builds reproduced that runner-up with 8, 10, 11
and 12 clients under fixed slots. The diagnostic does not
isolate the cause of the original difference.

## Estimate uncached Q4_K prompt rows before waiting

Compare `334e91d12` on a 19-core M2 Pro with Go 1.27.5.
Repeat the [smaller MLX4 burst experiment](perf-notes-omlx.md#smaller-mlx4-bursts-with-longer-inputs)
on Qwen3.5-2B-Q4_K_M, Qwen3.5-4B-MTP-Q4_K_M and
Qwen3.5-9B-Q4_K_M. The mapped Q4_K gate must support the
64-row tile and every layer must pass the 64-row scoring check.
The 0.8B model has no such tile. IQ4_XS also stays on its
earlier policy.

For 33–64 input tokens, the original 112-row scoring budget
estimated room for only one to three requests. Up to eight
64-token requests can share a 512-row prefill pass by reserving
the final token of each for scoring. Require capacity for at
least four equal requests. Check the actual slot, token and
prefill limits before extending the window.

### Separate prompt length from remaining work

First try collecting arrivals based on input length alone.
At eight clients the 2B model reached everyone on cold requests
in 288.1 versus 313.2 ms. But exact repeats took 24.9 versus
21.2 ms and extensions took 49.9 versus 46.4 ms. Most input
rows were already in the cache.

Use the queue's existing prefix estimate on the first request
when prompt reuse is enabled and there is room to wait. Release
the queue lock during the estimate. A shared token prefix alone
cannot rewind a recurrent model. Require a restorable state.
If at most 32 rows remain, keep the old collection budget.
This estimate only chooses a deadline. Sequence reservation
and scoring still check actual prompt state. The first request
after a quiet second starts immediately. A pair on a server
with spare capacity may still wait for more clients.

### Reproduce the warmed serving comparison

Use the same [short burst ID formula](perf-notes-omlx.md#cold-q4_k-prompt-bursts)
and eight greedy output tokens. Repeat these pairs of client
count and prompt length three times per process, numbering the
bursts continuously from zero.

```text
(1,48) (2,40) (4,33) (4,48) (4,64)
(8,32) (8,33) (8,40) (8,48) (8,56) (8,64) (8,65)
(12,40) (16,48) (16,64)
```

Warm up every shape with a cold request per client in the first
sweep. Exclude that sweep. In the next two, issue cold prompts,
exact repeats and five-token extensions. Use isolated homes and
`--calibrate auto --no-mmproj`. Launch revision, parent, parent,
revision. For the peer run llama-server `bb4caa754` once per
checkpoint with the same warmup and cold IDs, `-np 16 -c 8192
-ngl 999 -fa on`. The peer uses a smaller context pool.
Compare cold timings only across servers.

All 12 GoAI launches used fresh calibration and selected 16 slots.
Each build and model had 460 cold misses, 460 exact hits and 460
extensions with cached tokens. Report median milliseconds from
the first submission over 12 four-client bursts, 20 eight-client
bursts and four twelve-client bursts per build. Exclude the 32-
and 65-token controls from timings. The peer has half as many
bursts.

| Model | Clients | Cold first text for all | Cold completion | llama.cpp first text | llama.cpp completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 4 | 165.7 → 152.3 | 261.2 → 249.1 | 214.8 | 422.6 |
| 2B | 8 | 313.2 → 286.8 | 411.8 → 389.0 | 377.3 | 811.7 |
| 2B | 12 | 392.1 → 360.0 | 527.5 → 503.8 | 502.4 | 1084.1 |
| 4B | 4 | 403.2 → 351.0 | 583.0 → 544.3 | 512.5 | 958.4 |
| 4B | 8 | 797.6 → 664.4 | 998.7 → 871.8 | 887.6 | 1856.4 |
| 4B | 12 | 935.0 → 840.2 | 1224.6 → 1142.6 | 1200.6 | 2481.8 |
| 9B | 4 | 674.3 → 574.0 | 984.6 → 893.3 | 853.5 | 1523.9 |
| 9B | 8 | 1316.2 → 1090.7 | 1646.9 → 1427.5 | 1490.2 | 2972.6 |
| 9B | 12 | 1527.6 → 1391.4 | 1951.1 → 1872.7 | 2024.8 | 3957.3 |

At eight clients the repeat medians were 21.1 → 21.4 ms on 2B,
39.5 → 40.0 ms on 4B and 58.7 → 58.2 ms on 9B. Extensions took
46.5 → 46.6, 103.5 → 103.8 and 160.3 → 160.3 ms respectively.
Solo cold medians moved by at most 0.4 ms. Two-client cold
medians increased by 3.6–3.8 ms. At 16 clients, where the inputs
exceeded one tile, cold first text moved from 691.5 to 649.7 ms,
1721.7 to 1748.7 ms and 2932.4 to 2876.7 ms in model order.

### Replay the differing decisions

All 1380 paired texts on 2B matched, as did 1375 on 4B and 1379
on 9B. Both revised launches and one parent launch produced the
same text in each unequal pair. Against the 460 cold llama.cpp
comparisons per model, exact agreement was 432 → 432, 447 → 446
and 448 → 448 respectively.

Capture emitted IDs separately using `/completion` with
`return_tokens`, 16 fixed slots, calibration and speculation off.
Reproduce the same client count, burst index and stages. Verify
the decoded hashes against the original responses. Feed the prompt
and common continuation one token at a time through
`QuantQwen35.DecodeStep` with the CPU backend on the same GGUF.
At the first different position both choices ranked in the top
two. The CPU reference uses a different execution path and can
also differ from llama.cpp.

| Model | Burst | Client | Stage | Output position | CPU logit gap | Revised rank |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 4B | 27 | 6 | Extension | 7 | 0.000380 | 2 |
| 4B | 39 | 5 | Cold and repeat | 7 | 0.000059 | 1 |
| 4B | 43 | 9 | Extension | 1 | 0.001211 | 2 |
| 4B | 44 | 8 | Extension | 5 | 0.000378 | 2 |
| 9B | 36 | 6 | Extension | 1 | 0.001827 | 2 |

Compare independent prefill, batched scoring and restored states
at all 32 added lengths with eight clients, six lengths with four,
one mixed burst and a pair. Including the earlier cases, all
2384 distribution comparisons kept their top tokens. Maximum
total variation was 0.002931. Run once per checkpoint.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KPromptPeers$' -count=1 -v
go test -race ./nlp/gpu -run '^TestDenseBurst|^TestQueueEstimateRespectsCheckpoint' -count=10
```

## Collect longer prefixes before separate scoring

Compare `25c8fe52f` with the revised scheduler on a 19-core M2 Pro,
Go 1.27.5. At 65 tokens the 112-row joint scoring budget fits one
request. The idle scheduler could start that request before its peers
arrived. Four prompts of up to 128 tokens fit in a 512-row tile
when the last token runs separately. Keep the 64-row single prompt
and 112-row combined scoring limits unchanged.

For the eligible Qwen3.5 models below, check the slot and token
budgets before waiting. With 33–128 tokens, discount recoverable
prefixes and require more than 32 remaining rows. Give a pair
500 microseconds and extend to 3 ms only on a third arrival.
Measure both deadlines from the first submission. A single client
after a quiet second still starts immediately.

### Screen at fixed capacity and confirm with automatic calibration

First screen at 16 slots with calibration off. For four clients
at 65–128 tokens, median time until everyone saw text fell from
303 to 266 ms on 2B Q4_K_M and from 1130 to 916 ms on 9B MLX4.
The screen included first-use costs. All 216 paired texts matched.

For confirmation use fresh homes and automatic calibration.
Launch revision, parent, parent, revision. Submit simultaneous
OpenAI streaming completions with eight greedy output tokens and
prompt reuse enabled. Warm each shape once. Then run two sweeps
with a new first ID per client and burst, followed by an exact
repeat and a five-token extension. Use one client at 96 tokens,
two at 40, 64, 65, 96 and 128, four at 64, 65, 72, 80, 96, 112,
128 and 129, six at 80 and eight at 64 and 96.

Report median milliseconds from earliest send to the last client
receiving first text or final text. Each four-client row pools
24 cold bursts per build at lengths 65 through 128. Six and eight
clients have four cold bursts each at the indicated length.

| Model | Clients | Tokens | First parent | First revised | Final parent | Final revised |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B Q4_K_M | 4 | 65–128 | 273.6 | 264.6 | 373.7 | 362.8 |
| 2B Q4_K_M | 6 | 80 | 375.0 | 351.8 | 477.2 | 455.4 |
| 2B Q4_K_M | 8 | 96 | 578.5 | 580.5 | 687.3 | 678.4 |
| 9B Q4_K_M | 4 | 65–128 | 1149.8 | 1018.3 | 1398.1 | 1342.2 |
| 9B Q4_K_M | 6 | 80 | 1515.7 | 1378.3 | 1844.4 | 1711.5 |
| 9B Q4_K_M | 8 | 96 | 2308.6 | 2384.6 | 2652.3 | 2701.7 |
| 9B MLX4 | 4 | 65–128 | 1141.7 | 914.4 | 1369.9 | 1225.1 |
| 9B MLX4 | 6 | 80 | 1564.5 | 1241.6 | 1879.6 | 1561.8 |
| 9B MLX4 | 8 | 96 | 2229.8 | 2308.9 | 2559.6 | 2599.2 |

All launches selected 16 slots and 512 prefill rows. Eight
96-token prompts exceed one tile. First text regressed by 3.3%
on 9B Q4_K_M and 3.5% on MLX4 there. Single clients and pairs
at 65–128 tokens moved by at most 3.3 ms in median first text.
For four clients the corresponding repeat and extension medians
moved by at most 0.7 ms. All 2340 parent and revision text hashes
matched across both launch orders and all three stages.

Run the same warmed matrix once per GGUF with llama-server
`bb4caa754` and `-np 16 -c 8192 -ngl 999 -fa on`. For the 12
four-client cold bursts at 65–128 tokens, first and final text
took 367.4 and 647.3 ms on 2B and 1480.0 and 2413.5 ms on 9B.
Across all stages 382 of 390 texts on 2B and 379 of 390 on 9B
matched GoAI. The servers have different context budgets and
the timing comparison does not establish numerical equivalence.

### Validate the longer groups per checkpoint

Compare independent prefill with grouped scores and restored
sampling rows. Sweep every added length with four clients, six
pair lengths, one mixed burst and groups of seven at 65, six at
80 and five at 96. Bound generated IDs by vocabulary size.
Including earlier cases, 2B Q4_K_M passed 1536 comparisons,
9B Q4_K_M passed 1294 and 9B MLX4 passed 2200. Maximum total
variation was 0.002931 and all top tokens agreed.

Reject the extension on 4B Q4_K_M. In the four-client 95-token
case (round 80, client index 1), total variation was only
0.000410 but the greedy token changed. Keep its 64-token limit.
The 714 comparisons under that limit passed. Reproduce the
rejected probe by including width 2560 in `densePromptLimit`.
The scheduler controls waiting for arrivals. Already queued
prompts can still run together.

```sh
GOAI_TEST_Q4_K_QWEN35="$MODEL" go test ./nlp/gpu -run '^TestDenseQ4KPromptPeers$' -count=1 -v
GOAI_TEST_MLX_QWEN35_9B="$MLX_DIR" go test ./nlp/gpu -run '^TestDenseMLXPromptPeers$' -count=1 -v
go test -race ./nlp/gpu -run '^TestDenseBurst|^TestPromptPeerWindow' -count=10
```

The following SHA-256 values identify the GGUFs and both Qwen3.5-9B-4bit shards.

- `Qwen3.5-2B-Q4_K_M.gguf` `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
- `Qwen3.5-9B-Q4_K_M.gguf` `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`
- `Qwen3.5-4B-MTP-Q4_K_M.gguf` `3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630`
- `model-00001-of-00002.safetensors` `a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd`
- `model-00002-of-00002.safetensors` `b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d`

## Finish short MLX4 replies before a cold prefill

Compare `a5d651581` with the revised scheduler using Go 1.27.5
and the 19-core M2 Pro. Use the same Qwen3.5 checkpoints and
[streaming setup](#collect-longer-prefixes-before-separate-scoring)
as the preceding experiment.

### Test the cost of waiting for everyone

First try collecting eight clients for two passes. Splitting
each prefix at 64 rows changed greedy tokens on all three
eligible checkpoints in the independent score sweep. For each
length from 65 through 128, compare eight grouped logits and
eight restored rows with individual prefill. Keeping four
whole prefixes per pass avoided those changes on 2B Q4_K_M
and 9B MLX4 but still failed two comparisons on 9B Q4_K_M.

Even where the scores passed, waiting for both passes before
sampling penalized early clients. With automatic calibration,
use four bursts per build at each of 72, 80, 96, 112 and 128
tokens, eight simultaneous clients and eight greedy outputs.
On 9B MLX4 the median time until everyone saw text fell from
2310.9 to 1929.9 ms, but the mean across clients rose from
1760.0 to 1972.8 ms. On 2B the mean rose from 527.0 to
561.8 ms. Reject both collection changes.

### Hold arrival order constant

Launch the revised server, parent, parent and revision with
fresh calibration directories. All selected 16 slots, 512
prompt rows and 31 mixed rows. Use the 9B MLX4 checkpoint.
Start one to four clients together, then send another four
120 ms later during the first prefill. Use distinct first
token IDs to prevent prefix hits. Warm each shape once with
eight outputs and run two measured sweeps per launch.

Four fresh 96-token inputs need 380 prefix rows. Eight decode
steps could process at most 248 mixed rows, leaving another
prompt pass. Finish the earlier short replies and run the
four prefixes together. Only defer when the prefixes fit the
prompt budget and exceed the available mixed rows. Limit this
to 65–128 token prompts, at most eight output tokens in the
active group and at most 32 mixed rows per step. A partial
prefix, intervening checkpoint or new decode behind the
waiting group prevents the deferral. No admission window or
per-step row budget changes.

Measure elapsed milliseconds from earliest send to final
nonempty text. Average each group's last response and the
mean across clients separately. Use 96 input tokens for one
to three initial clients. For four initial clients pool 80,
96 and 128 tokens. Each input length has four paired bursts
per output length.

| Earlier clients | Outputs | Earlier last, parent → revised | Later last, parent → revised | All clients mean, parent → revised |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 1128.4 → 483.9 | 1875.6 → 1776.5 | 1707.9 → 1499.6 |
| 2 | 8 | 1361.5 → 759.8 | 2128.0 → 2051.5 | 1857.1 → 1596.2 |
| 3 | 8 | 1624.2 → 1071.8 | 2411.2 → 2366.6 | 2060.8 → 1788.4 |
| 4 | 4 | 1439.1 → 1171.7 | 2356.9 → 2340.0 | 1897.8 → 1755.7 |
| 4 | 8 | 1883.3 → 1350.4 | 2710.8 → 2696.2 | 2285.6 → 2000.6 |

At four plus four clients and eight outputs the later group
lost 29.9 ms at 80 tokens but gained 44.9 ms at 96 and 28.8 ms
at 128. Mean first text across clients fell from 1752.8 to
1713.4 ms. Include 64-token inputs with four and eight outputs
and 96-token inputs with two and sixteen outputs as additional
checks. All 464 paired response hashes matched. Leave GGUF
unchanged. In a separate fixed-slot screen the later group on
9B Q4_K_M finished 151 ms later with eight outputs.

### Check simultaneous arrivals and replay

Repeat with simultaneous arrivals, eight output tokens and
the opposite launch order. Use four clients at 128 tokens,
six at 80, eight at 64, 65, 72, 80, 96, 112, 128 and 129, and
twelve at 80. Run a cold request, exact repeat and five-token
extension for each client. Median time to first text for all
eight clients at 65–128 tokens was 1967.4 versus 1969.7 ms.
At 96 tokens alone the median rose from 2125.8 to 2312.5 ms
across four bursts while mean client time fell from 1812.2
to 1750.4 ms. Simultaneous sends do not guarantee the same
split between active and waiting clients. This policy does
not resolve the general eight-client slowdown.

Of 1032 paired texts, two extensions differed. The affected
clients restored 111 and 79 rows, respectively, so their
prefixes were ineligible. Across the simultaneous runs here
and in the earlier two-pass experiment, the unmodified parent
produced both hashes for each prompt. Independent MLX-LM
replay with float32 model dtype matched one of two parent
launches and neither revised launch for the first prompt,
and both parent launches and one revised launch for the
second. The cause of the existing variation remains open.

The grouped and restored score sweep retained all 2200 top
tokens with maximum total variation 0.000985. Reproduce with
`TestDenseMLXPromptPeers` above. Use `TestDenseBurstFinishShortReplies`
to check scheduling, budget limits and fallback cases.

## Short Qwen3 prompt groups

Compare `99b49ec1d` with the revised scheduler on a 19-core M2 Pro,
Go 1.27.5. Use Qwen3-4B-Instruct-2507-Q4_K_M and Qwen3-8B-Q4_K_M.
Their SHA-256 digests are
`3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`
and `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.

The first request could start before the other clients arrived.
On a busy server the late prompts then competed with decode for
32 mixed rows per step. First try collecting requests before
prefill. At 16 clients with 32 input tokens each on 8B, the
fixed-slot screen improved the median time until everyone saw
text from 1936 to 1444 ms but raised mean client time from
1114 to 1444 ms. Keep the window to 2–8 tokens.

Use the mapped Q4_K tile policy with paged F16 KV. A lone
request after a quiet second starts immediately. Otherwise wait
up to 500 microseconds, extending to 3 ms after a third request.
Count from the first submission. Stop at 16 requests or earlier
when slots or row budgets run out. An estimated partial hit on
the first request skips the wait. Exact hits can decode together.

On 4B, score the last row of each fresh prompt in the same pass
and remember the full prompt for reuse. Keep the separate decode
on 8B. Joint scoring passed the independent first-token checks
on both models but changed the sixth generated token for client
2 of burst 67 on 8B. After input `7702 32 14689 6522 3790 28051`
and common output `573 11 2515 403 526`, the CPU QuantQwen3
decoder ranked token 11 first and token 8 second by 0.002703.
The joint pass picked 8. Separate scoring restored 11 and the
full response hash agreed with the parent and llama.cpp.

### Automatic short prompt sweep

Use fresh calibration homes and run revision, parent, parent,
revision on 4B and the reverse order on 8B. All selected 16 slots,
with 256 prefill rows on 4B and 512 on 8B. Start after three GPU
utilization samples below 5%. Submit simultaneous streaming
completions with prompt caching, temperature zero, repeat penalty
one, EOS ignored and eight outputs. For 1, 2, 4, 8 and 16 clients
in turn, visit lengths 2, 4, 6, 8 and 9. Use these arrays in order.

- `32 14689 6522 3790 28051 6265 11 30801`
- `2 5805 15015 271 58 20077 5674 9251`
- `1662 37158 271 464 318 198 197 1`

For zero-based
burst j and client i, prepend ID `1000 + 100*j + i` to the
first length minus one IDs of array `(i+j)%3`. Warm up all 25
shapes once, then run two more sweeps with an exact repeat and
an extension by `623 13983 3665 25 4156` after each cold burst.

The table reports median milliseconds from earliest send until
all clients saw first text. The mean includes every client's
first text time from that same origin. Pool 16 cold bursts per
GoAI build and client count across lengths 2, 4, 6 and 8.
Run one llama-server `bb4caa754` sweep with the same warmup,
two measured passes and `-np 16 -c 8192 -ngl 999 -fa on`.
Its context budget differs from GoAI's automatic plan.

| Model | Clients | Parent | Revised | Mean parent | Mean revised | llama.cpp median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B | 1 | 25.3 | 25.7 | 25.3 | 25.6 | 51.1 |
| 4B | 2 | 74.8 | 37.8 | 50.7 | 35.0 | 77.2 |
| 4B | 4 | 85.0 | 48.5 | 70.4 | 48.1 | 90.2 |
| 4B | 8 | 108.8 | 79.7 | 103.6 | 78.9 | 160.8 |
| 4B | 16 | 218.5 | 140.4 | 170.9 | 159.1 | 187.8 |
| 8B | 1 | 42.3 | 42.4 | 42.3 | 42.5 | 85.4 |
| 8B | 2 | 96.1 | 94.8 | 86.8 | 89.8 | 126.7 |
| 8B | 4 | 138.5 | 112.2 | 116.9 | 112.8 | 138.7 |
| 8B | 8 | 176.9 | 143.6 | 172.4 | 143.9 | 259.6 |
| 8B | 16 | 366.9 | 243.8 | 286.4 | 243.0 | 308.9 |

The earliest client can wait longer. With 16 clients its median
rose from 26.3 to 139.7 ms on 4B and 43.4 to 243.1 ms on 8B.
Median time until everyone received final text fell from 460.5
to 396.6 ms and 764.9 to 667.9 ms, respectively. On exact repeats
the corresponding first-text medians fell from 58.9 to 41.2 ms
and 94.0 to 65.5 ms.

All 1860 paired 4B hashes matched. On 8B, 1859 of 1860 matched.
One six-token input with a five-token extension varied between
parent runs. Both revised outputs matched llama.cpp on that case.
Across the full sweep the revised builds matched 911 of 930
llama.cpp texts on 4B and 828 of 930 on 8B. These timings do
not establish numerical equivalence across engines.

For each model compare independent Metal prefill and decode
against the grouped result and exact replay at every length
from 2 through 8 with 2, 4, 8 and 16 clients plus a mixed group.
All 904 comparisons kept their greedy token. Maximum total
variation was 0.002423.

```sh
GOAI_TEST_QWEN3_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestQwen3PromptPeers$' -count=1 -v
go test -race ./nlp/gpu -run '^TestQwen3Prompt|^TestDenseBurst|^TestDensePeerScoring' -count=10
```

## Short Qwen3 suffixes after a shared prefix

At `c5c1b5f44` a four-token prompt could share a prefill pass
with other arrivals. The same four tokens appended to a cached
128-token prefix exceeded the eight-row admission limit because
the scheduler counted all 132 input tokens.

Estimate the reusable prefix outside the queue lock only when
it could change admission. Charge the remaining rows against
both budgets, including the final token needed for exact replay.
On 4B, use the actual restored position to check joint scoring.
A short remainder created by processing a chunk in the current
request stays on the ordinary path. Keep 8B scoring separate.

Repeat the [short prompt sweep](#automatic-short-prompt-sweep)
on the same M2 Pro, Go 1.27.5 and Q4_K_M checkpoints. Use fresh
automatic calibration in revision, parent, parent, revision order
on each model. Before warmup, send the shared prefix once and
wait for completion. Prepend it to every request. To reproduce
the prefix, start with ID 32 and cycle through the following
IDs until there are 128 tokens in total.

```text
14689 6522 3790 28051 6265 11 30801 11 321 12266 30459 13 39132
82 3150 33606 11 9403 854 11 5640 5821 11 321 279 1324 314 6522
20406 13 2302 9150 1330 10964 321 1830 836 22980 1754 1936 13
24323 287 2426 264 2880 314 279 8059 1433 748 5395 628 1716
9403 12348 321 3019 836 14856 13 357
```

All measured GoAI and llama.cpp requests reported the expected
cached tokens.
For a suffix of length n these were 128 on first use, 128+n−1
on exact repeat and 128+n on the five-token extension. Pool
16 bursts per client count and build at n = 2, 4, 6 and 8.
Report median milliseconds until all clients saw first text
and mean milliseconds across clients, both from earliest send.

| Model | Clients | Parent | Revised | Mean parent | Mean revised |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 1 | 26.1 | 26.6 | 26.2 | 26.6 |
| 4B | 2 | 62.2 | 39.6 | 54.0 | 39.8 |
| 4B | 4 | 88.3 | 50.3 | 73.6 | 50.3 |
| 4B | 8 | 114.9 | 84.3 | 107.2 | 83.8 |
| 4B | 16 | 228.4 | 150.3 | 179.0 | 168.9 |
| 8B | 1 | 43.2 | 43.6 | 43.2 | 43.7 |
| 8B | 2 | 89.6 | 95.5 | 90.7 | 91.6 |
| 8B | 4 | 141.5 | 115.2 | 118.0 | 115.4 |
| 8B | 8 | 183.4 | 148.9 | 177.0 | 149.2 |
| 8B | 16 | 381.4 | 253.1 | 294.3 | 252.4 |

At 16 clients the earliest response moved from 27.2 to 149.7 ms
on 4B and 44.6 to 252.4 ms on 8B. Median time until everyone
received final text fell from 481.3 to 419.2 ms and 793.2 to
691.7 ms respectively. The 8B pair regressed by 5.9 ms to first
text. Single-client medians changed by at most 0.5 ms.

Including nine-token controls, repeats and extensions, 3718 of
3720 paired responses matched on text. One extension per model
varied between parent launches. Both revised launches agreed
with one parent output in each case. In the initial fixed-slot
screen, one 4B suffix differed. Both builds reproduced both
answers in native replay. Independent Qwen3 CPU decoding
ranked the two choices first and second, 0.001372 logits apart.

Run `TestQwen3PromptPeers` as above on each model. Compare cold
and cached prompts against individual prefill and decode, then
restore every sequence and compare the scores again. All 1808
comparisons kept their greedy token. Maximum total variation
was 0.002423.

Use one llama-server `bb4caa754` launch per model with
`--kv-unified -np 16 -c 8192 -ngl 999 -fa on` and the same
priming and sweeps. Context capacity differs from GoAI's.
At 16 clients the median until everyone saw text was 189.6 ms
on 4B and 311.4 ms on 8B. Across all stages, 917 of 930 4B
responses and 865 of 930 8B responses matched the revised
server. For the two variable extensions llama.cpp matched
the revised output on 8B and the other parent output on 4B.

## Share the first partial KV page

At `f5523a314`, concurrent prompts could share complete 32-token
pages and a partial tail after a complete page. Distinct branches
sharing just 8–31 initial tokens recomputed those rows for every
client. For the measured dense models, let the leader stop at
the branch even for unequal lengths. Each follower copies a
private page before writing its suffix. Charge only committed
rows as hits. If no spare page is available, the follower can
prefill its own rows. The existing reuse and adapter checks
still apply. No new wait is added.

### First-page benchmark

Use Go 1.27.5 and the 19-core M2 Pro with these Q4_K_M files.

| Checkpoint | SHA-256 |
| --- | --- |
| Qwen3-4B-Instruct-2507 | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Qwen2.5-Coder-7B-Instruct | `9a961bb225cb2b9fd84b2297df0d53089895c049d7d9dc5f5f8aebbcd3247872` |
| Granite-4.2-3B | `d8c0c39e0b775ff4e7ed1ed7f0593d27158acb063b07b132fa4f134b2075567f` |
| Phi-4-mini-instruct | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` |

Use the [short prompt streaming setup](#automatic-short-prompt-sweep)
and its three token arrays, extending the first with the
[128-token sequence](#short-qwen3-suffixes-after-a-shared-prefix).
Launch revision, parent, parent, revision with fresh calibration
directories. Use 2, 4, 8 and 16 concurrent clients, each at 8,
16, 24 and 31 common tokens. Add eight-client controls with 7
and 32 common tokens and a 20-token prompt with distinct first
IDs. Warm these 19 shapes once, then run two more sweeps.

For zero-based burst j including warmup and zero-based client i,
use ID `1000 + 100*j` followed by the first L−1 IDs from array 0
for a common length L. Append ID `20000 + 100*j + i` and the
first `2 + i%4` IDs from array `(i+j)%3`. At eight clients and
16 shared tokens, also repeat once and append five tokens as
in the preceding sweep. Use eight greedy output tokens throughout.

At 16 clients the table pools 16 cold bursts per build. Times in
milliseconds start at the earliest send. First and final columns
are medians until everyone saw text or finished receiving text.
The mean covers all clients' first text times.

| Model | First parent → revised | Mean parent → revised | Final parent → revised |
| --- | ---: | ---: | ---: |
| Qwen3 | 897.8 → 225.7 | 605.7 → 194.0 | 1098.2 → 471.2 |
| Qwen2.5-Coder | 1411.8 → 361.4 | 962.7 → 309.8 | 1716.1 → 724.3 |
| Granite | 797.6 → 195.7 | 538.2 → 175.5 | 984.8 → 420.6 |
| Phi | 811.5 → 193.4 | 552.7 → 174.6 | 1005.6 → 427.8 |

The earliest client's median at 16 clients improved by 5.6 ms
on Qwen3 and 1.1 ms on Phi. It regressed by 14.5 ms on Coder
and 5.2 ms on Granite. Across all four client counts the parent
reported zero shared header hits. The revision reused the
header for every follower in 255 of 256 eligible bursts. In
one eight-client Qwen3 burst five followers reused 31 rows.

### Check the branch independently

Queue all clients before running the scheduler. Sweep every
header length from 8 to 31 with four clients, using sixteen at
the endpoints. Compare the entire score vector of each branch
to a separate full prefill and decode. All 480 comparisons kept
their top token with maximum total variation 0.001906. Exclude
Qwen3-8B. At 27 common tokens, client 3 changed its greedy token
despite total variation of 0.000581. The parent passed that case.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseFirstPageFork$' -count=1 -v
go test -race ./nlp/gpu -run '^TestFirstPagePromptFork|^TestConcurrentPromptTailPolicy' -count=10
```

Of 2560 paired response hashes, 2559 matched. Granite burst
26, client 0 differed at output token two in one launch. Both
hashes also occurred in fixed-slot native replay. Independent
CPU decoding ranked ID 3900 first and 220 second by 0.001887
logits. Both automatic parent launches and one revised launch
picked 3900. The remaining revised launch picked 220.

### Unified KV control

Run llama-server `bb4caa754` once per checkpoint with the same
IDs, warmup and two measured sweeps. Use `--kv-unified -np 16
-c 8192 -ngl 999 -fa on`. GoAI used its automatic context limits.
For 16 clients the first-text medians were 695.3 ms on Qwen3,
1245.9 ms on Coder and 609.2 ms on Granite. Across all stages
312, 312 and 270 of 320 texts respectively matched the first
revised launch. These timings do not establish numerical parity.

Exclude Phi from the peer timing comparison. The streaming
client received neither text nor usage for 23 measured requests
across 20 of 42 bursts, including a missing response in each
16-client burst with an 8–31 token header. A separate retry
with special-token output also failed during warmup.

## Bound the Qwen3-8B first-page copy

On the 19-core M2 Pro with Go 1.27.5, compare `70da4cc65`
with the revised scheduler using Qwen3-8B-Q4_K_M
(SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`).
The [previous sweep](#share-the-first-partial-kv-page) excluded
8B after a changed greedy token on a 27-token common header.

For branches sharing 17–31 tokens, copy 17 rows of the first
KV page and recompute the remaining rows in each branch.
The mapped Metal projection can use two eight-row tiles and
a single dot-product row at 17 rows. This split is empirical.
Complete matches and full pages keep their existing rules.
The other four measured families retain their eight-row
minimum and can share all 31 rows of a partial page.

### Search and replay

Rounding the 27-row split down to 24 still changed the token.
Capping copies at 16 passed the original 120 checks. Server
replay then exposed another sensitive case at 24 common rows.
The CPU and independent Metal paths disagreed on that case,
so keep both comparisons separate. With a fresh KV pool for
each variant, the 17-row copy retained the independent Metal
top token on the 24-, 27- and 31-row probes. Keep all five
sensitive bursts in `TestQwen3FirstPageDecisions`. They compare
the scores for the first generated token. Check later tokens
through the streaming runs.

### Confirmation

Use the [first-page benchmark](#first-page-benchmark) with 2,
4, 8 and 16 clients and headers of 19, 21, 24, 27 and 31 tokens.
Append eight-client cases at 18, 32 and zero shared tokens
and a 16-client case at 16. Repeat and extend the eight-client
24-token burst. Run all 24 shapes once for warmup and twice
for measurement. Use fresh automatic calibration in parent,
revision, revision, parent order. Each chose 16 slots and
512 prefill rows.

Then run held-out bursts without changing the policy. At 4,
8 and 16 clients use 17, 18, 22, 25, 28 and 30 common tokens.
For zero-based burst j starting at 72 and client i, start
with ID `9000+j`, take the first L−1 IDs from the first line
below, append ID `23000+100*j+i` and take the first `1+i%7`
IDs of the second line.

```text
13 198 1267 28336 10314 2535 23 271 989 318 198 197 18721 291 89494 28336 10314 283 79084 198 3139 589 89494 493 434 799 314 279 1483 1330
2483 4797 198 29 25045 11 59666
```

Report median milliseconds from earliest send until everyone
saw first or final text. Mean first text includes all clients.
Exclude repeats, extensions and headers outside 17–31 rows.
Each model build has 20 initial bursts per client count (24
at eight clients) and 12 held-out bursts per client count.

| Set | Clients | First parent → revised | Mean first parent → revised | Final parent → revised |
| --- | ---: | ---: | ---: | ---: |
| Initial | 2 | 217.9 → 190.9 | 197.2 → 176.9 | 497.3 → 464.5 |
| Initial | 4 | 442.2 → 244.6 | 351.8 → 234.3 | 718.6 → 529.4 |
| Initial | 8 | 840.3 → 365.2 | 606.3 → 342.8 | 1120.9 → 653.3 |
| Initial | 16 | 1724.5 → 814.2 | 1162.3 → 610.5 | 2028.4 → 1195.1 |
| Held out | 4 | 452.9 → 224.7 | 325.5 → 217.8 | 732.7 → 513.1 |
| Held out | 8 | 867.7 → 369.3 | 604.6 → 342.4 | 1159.6 → 657.2 |
| Held out | 16 | 1737.1 → 822.7 | 1126.4 → 555.8 | 2028.4 → 1189.8 |

Every follower in the 120 eligible revised bursts reused 17
rows. In held-out four-client bursts, the earliest client
waited 203.7 ms instead of 101.5 ms. At 16 clients that
median stayed at 102.2 ms. With the same IDs and unified
KV flags as above, one llama-server `bb4caa754` launch took
1427.7 ms until all 16 held-out clients saw text. Both revised
launches matched 535 of its 580 response hashes. Parent
launches matched 534 and 533.

All 336 held-out text pairs matched. Across the full comparison,
1155 of 1160 matched. Four inputs accounted for the five
differences. Both revised launches agreed on all 580 responses.
Three inputs varied between parent launches, including one
with no shared header. On the fourth, burst 63 client 10, both
builds were internally consistent but differed at output token
four. CPU replay ranked the revised token 697 first and the
parent token 279 second by 0.003305 logits. The first different
token on all four inputs agreed with the CPU on the revised
path. This is a local check at the common prefix of each pair.

Run the first-page sweep on all five checkpoints above and
the extra decision cases on Qwen3-8B. All 660 comparisons with
independent Metal scoring preserved the top token. Maximum
total variation was 0.001906.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseFirstPageFork$' -count=1 -v
GOAI_TEST_QWEN3_Q4_K="$QWEN3_8B" go test ./nlp/gpu -run '^TestQwen3FirstPageDecisions$' -count=1 -v
```

## Share partial pages after a complete prefix

At `46febf238` a group could reuse a partial first KV page.
After a full page, a pending leader stopped at the previous
32-token boundary if a follower had a different prompt length.
For a shared 56-token header this could duplicate the last 24
rows across the burst. A leader that had already processed the
header could supply all 56 rows, making the result sensitive to
arrival order.

Allow the five measured dense models to stop at the branch when
both prompts have distinct suffixes and the partial page has at
least eight shared rows. The first-page limits stay unchanged.
A prompt ending at the branch still cannot force an unaligned
stop on a longer prompt. Without a spare page, reuse the full
pages and let the follower compute the remaining rows.

### Count work before measuring the server

Use Go 1.27.5 on the 19-core M2 Pro and the five Q4_K_M files
identified in the [four-model sweep](#first-page-benchmark) and
[Qwen3-8B sweep](#bound-the-qwen3-8b-first-page-copy). Queue
16 distinct prompts before starting the scheduler. Vary suffix
length from 3 to 18 tokens. Request one greedy token per client.
In the same binary disable partial stops for the pages arm and
enable them for the tail arm. Run each arm twice and report the
second three-iteration mean in milliseconds, after first use.
These runs include scheduler startup and completion.

| Model | 56 tokens, pages → tail | 95 tokens, pages → tail | 255 tokens, pages → tail |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 902.2 → 404.7 | 1059.0 → 591.7 | 1472.8 → 1162.4 |
| Qwen3-8B | 1658.4 → 665.6 | 1885.3 → 953.4 | 2548.6 → 1877.8 |
| Qwen2.5-Coder | 1515.1 → 646.1 | 1729.0 → 945.1 | 2361.3 → 1848.5 |
| Granite | 757.3 → 371.0 | 923.6 → 534.6 | 1286.8 → 1053.7 |
| Phi | 834.2 → 372.7 | 1001.1 → 537.9 | 1377.5 → 1065.0 |

Executed prefill rows dropped from 546 to 208, 650 to 309 and
872 to 624 respectively on each checkpoint. At 255 tokens a
perfect fork would use 407 rows. The measured result reflects
limited spare pages. Each run checks actual row accounting.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseSecondPageFork$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDensePromptForkTail$' -benchtime=3x -count=2
```

### Compare arrival timing

Repeat the [first-page streaming protocol](#first-page-benchmark)
with automatic calibration, revision, parent, parent, revision.
For 2, 4, 8 and 16 clients visit common lengths 40, 48, 56, 63,
88 and 95. Use the same ID formula, taking the first `2+i`
entries of the suffix array for client i. Use array 0 from the
128-token shared prefix above. Extend arrays 1 and 2 as follows.

```text
2 5805 15015 271 58 20077 5674 9251 2349 1074 5039 877 4291 87 3122 16 18
1662 37158 271 464 318 198 197 1 7066 1 198 197 39441 36176 1 271 197
```

Include eight-client
controls at 39 and 64 common tokens and the distinct-first-ID
control. Repeat and extend the eight-client 56-token burst.
Warm the 27 shapes once and measure two sweeps per process.

Pool 24 cold bursts per build and client count across the six
eligible lengths. Report median milliseconds to first text for
all clients and mean milliseconds across clients, both from
earliest send. Compare one llama-server `bb4caa754` launch with
the same inputs, `--kv-unified -np 16 -c 8192 -ngl 999 -fa on`.
GoAI used automatic context sizes.

| Model | Clients | Parent → revised median | Parent → revised mean | llama.cpp median |
| --- | ---: | ---: | ---: | ---: |
| 4B | 2 | 177.6 → 156.1 | 184.5 → 158.6 | 252.5 |
| 4B | 4 | 188.0 → 171.7 | 204.2 → 176.0 | 461.4 |
| 4B | 8 | 266.9 → 246.8 | 303.7 → 230.6 | 911.5 |
| 4B | 16 | 545.5 → 537.4 | 467.6 → 415.9 | 1888.5 |
| 8B | 2 | 325.6 → 253.3 | 321.2 → 265.5 | 461.1 |
| 8B | 4 | 315.5 → 276.9 | 361.5 → 288.1 | 844.4 |
| 8B | 8 | 467.3 → 399.5 | 581.3 → 381.0 | 1678.8 |
| 8B | 16 | 900.2 → 865.4 | 736.6 → 685.9 | 3480.5 |

The revised scheduler reused the whole header for every follower
in 192 of 192 eligible bursts. The parent managed that in 113.
At 16 clients the earliest response regressed from 203.0 to
222.3 ms on 4B and from 339.5 to 369.0 ms on 8B. At eight
clients it improved from 232.4 to 202.2 ms and 386.5 to 339.6 ms.

### Verify scores and replay differences

Queue all requests before scheduling and compare each branch
with independent Metal prefill followed by decode. Test every
common length from 40 to 63 with four clients and sixteen at
the endpoints. All 600 comparisons across the five models kept
their top token. Maximum total variation was 0.001582.

Of 1760 paired streaming texts, 1755 matched. Replay all four
affected bursts in fixed order on both Qwen3 checkpoints.
All 60 first-token score comparisons passed. Use native token
outputs to reproduce both response hashes and teacher-force
the common output prefix on the CPU. These are the first
different tokens. The rank column refers to the revised token
in the differing pair.

| Model | Burst | Client | Output position | CPU top-two gap | Revised rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 33 | 0 | 6 | 0.006059 | 1 |
| 4B | 66 | 0 | 2 | 0.001705 | 2 |
| 8B | 31 | 0 | 1 | 0.002761 | 1 |
| 8B | 46 | 8 | 5 | 0.001065 | 2 and 1 |

Burst 33 needed a timing control to recover both outputs.
Sending client 0 first or 20 ms after its peers produced the
same respective choices on both builds. At burst 46 both builds
varied across runs. Each revised launch matched 433 of 440
llama.cpp texts on 4B and 412 of 440 on 8B. Matching cache
lengths alone cannot establish score parity.

## Recycle idle pages at the KV limit

Compare `82e5578b9` with the revised scheduler using Go 1.27.5
on the 19-core M2 Pro. Use the same five checkpoints and
[prequeued benchmark](#count-work-before-measuring-the-server).
The 255-token case previously computed 624 rows. Sharing all
255 rows leaves 407 rows to compute across 16 clients.

Trace the pool on the old path when the free list is empty.
On Qwen3-4B, 255-token copies failed with 256 of 256 pages
committed and 222–240 of those pages idle. The follower had
zero or seven pages and needed eight. Recomputing the tail
would also require a destination page.

In the dense paged fork path, try the existing idle-page
recycler when the pool has reached capacity and the follower
needs another page. Protect the matched chain and recurrent
checkpoints. The source remains live. If the pool can grow,
or the follower already owns a tail, keep the free-page-only
copy path. If recording fails, the reclaimed destination stays
free and the follower can still use the full shared pages.

### Compare committed work

Run the entire benchmark in the same order on each build.
Use the second three-iteration mean for the tail arm. The
first arm and earlier lengths affect how many pages remain
available. Times are milliseconds for one prequeued burst
with a single greedy output per client.

| Model | 56 tokens, parent → revised | 95 tokens, parent → revised | 255 tokens, parent → revised |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 411.3 → 411.7 | 591.5 → 479.1 | 1163.2 → 788.7 |
| Qwen3-8B | 665.0 → 660.3 | 952.0 → 770.3 | 1869.6 → 1265.1 |
| Qwen2.5-Coder-7B | 645.6 → 646.2 | 945.6 → 768.0 | 1850.3 → 1239.8 |
| Phi-4 Mini | 373.3 → 372.6 | 538.2 → 437.5 | 1065.4 → 715.7 |
| Granite-3B | 371.2 → 371.0 | 534.1 → 435.3 | 1052.8 → 712.7 |

All five checkpoints processed the same row counts. The
56-token control stayed at 208 rows. At 95 tokens the count
fell from 309 to 247. At 255 tokens it fell from 624 to 407.

### Exercise eviction through the server

Use the preceding streaming setup with `--calibrate off -np 16
--kv-unified -c 2048 --kv-unified-per-slot 256 --spec-type none`.
This sets a 64-page shared budget. Run parent, revision, revision,
parent with fresh processes. Release 16 clients together at
common lengths L = 52, 84, 116, 50, 82 and 114. Use the same
header ID formula as the [first-page benchmark](#first-page-benchmark).
After each distinct branch ID take the first `24 - (L % 32)`
IDs of its suffix array. Eight greedy outputs leave a complete
last page in the cache after consuming seven generated tokens.
Warm up once and time two sweeps per process.

Report median milliseconds from earliest send until everyone
received first or final text across 24 measured bursts per build.
The mean first-text column includes all clients.

| Model | First parent → revised | Mean first parent → revised | Final parent → revised |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 1062.4 → 369.2 | 739.3 → 334.9 | 1249.9 → 622.7 |
| Qwen3-8B | 1756.9 → 631.7 | 1241.6 → 555.4 | 2061.5 → 1045.1 |

All 15 followers in each measured burst reported the entire
header on the revised build. The parent reported only complete
pages. The earliest client's median moved from 224.4 to 228.7 ms
on 4B and from 454.2 to 379.9 ms on 8B. All 768 paired texts
matched.

Repeat once per build with 16384 shared tokens and 1024 per
slot. Median first text for all clients went from 402.0 to
399.3 ms on 4B and 659.5 to 670.2 ms on 8B. All 384 text
pairs matched. The large gains require a saturated pool with
idle pages available for eviction.

Run llama-server `bb4caa754` once per model with the same IDs
and `-np 16 -c 2048 --kv-unified -ngl 999 -fa on`. Median first
text for all clients took 2369.9 ms on 4B and 4381.2 ms on 8B.
Of 192 responses per model, 187 and 171 respectively matched
GoAI. The servers differ in cache policy and per-slot limits.

### Verify page ownership

Fill a 64-page pool with published prompts before admitting
16 requests with a common 95-token prefix. All 80 score vectors
across the five models preserved the independent greedy token.
Maximum total variation was 0.002522. The small Metal fixture
also produced identical source and follower logits for F16,
Q8 and mixed Q8/Q4 KV.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseForkFullPool$' -count=1 -v
go test ./nlp/gpu -run '^TestMetalForkRecyclesIdlePage$' -count=3
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestPagedForkIdleVictim|^TestBranchCopyProtectsMatchedIdlePages'
```

## Recover the last page on exact replay

Compare `3985c9236` with the revised scheduler using Go 1.27.5
on the 19-core M2 Pro. Use the same Qwen3-4B-Instruct-2507
and Qwen3-8B Q4_K_M files as the [short prompt runs](#short-qwen3-prompt-groups).

The decoder excludes the final input token from the prefix
lookup so it can produce fresh logits. At a 32-token boundary
the page containing that token may already be published. If
the free list was empty, the parent could recompute 31 rows
even with idle pages available.

When a matching tail needs a new page, try the ordinary pool
reservation before copying if growth is possible and idle
pages exist. At capacity, use the protected idle-page recycler
also used by [active forks](#recycle-idle-pages-at-the-kv-limit).
Protect the source explicitly. It can be first in the idle
queue and outside the prefix chain. Leave the published page
intact so other requests can still read it. If no eligible page
exists, keep the full-page fallback.

### Separate the page boundary from cache capacity

Use eight simultaneous streaming completions, 16 slots and
the preceding 2048-token shared pool configuration with a
256-token per-slot limit. Run revision, parent, parent,
revision. For zero-based burst j and client i at length L,
start with ID `1000 + 100*j + i`, append the first L−2 IDs
of the [128-token sequence](#short-qwen3-suffixes-after-a-shared-prefix)
and end with ID `100 + 13*j + i`. Use prompt caching, temperature
zero, repeat penalty one and ignore EOS. Prime each burst with
one output token and wait for every response before replaying.

Visit 32, 64, 96 and 128 tokens three times with one output on
replay. Discard the first sweep. Then visit 63 and 65 with one
output, followed by 64, 96, 128 and 32 with eight replay outputs.
Report median milliseconds from earliest send to the last client
receiving first or final text. Each build contributes 16 measured
aligned bursts with one output and eight with eight outputs.

| Model | Replay outputs | First parent → revised | Final parent → revised |
| --- | ---: | ---: | ---: |
| 4B | 1 | 483.4 → 31.1 | 483.4 → 31.1 |
| 8B | 1 | 788.6 → 47.9 | 788.6 → 47.9 |
| 4B | 8 | 581.1 → 32.9 | 750.0 → 205.6 |
| 8B | 8 | 973.9 → 49.0 | 1257.3 → 339.5 |

On the aligned one-token repeats every revised request reused
at least L−1 tokens. Every parent request reused L−32. At
eight outputs, 60 of 64 revised clients per model reused
L−1, compared with eight on the parent. At 63 and 65 input
tokens both builds reused all but the sampling token. The 4B
63-token median rose from 31.5 to 33.3 ms. Across all shapes
and priming requests, 895 of 896 paired texts matched.

### Check the automatic plan

Repeat in the same order with fresh homes and automatic
calibration, without explicit slot, context, pool or speculation
settings. Aligned one-token median replay stayed at 34.8 ms on
4B and moved from 52.0 to 51.9 ms on 8B. The parent missed 31
rows on five of 128 requests on 4B and six of 128 on 8B. The
revision had no such misses. The slowest of 16 bursts went from
147.0 to 37.4 ms on 4B and 234.1 to 55.1 ms on 8B. These are
observed maxima from small samples. Cold 8B median latency rose
from 1505.1 to 1523.1 ms. Again 895 of 896 paired texts matched.

In each configuration only 4B burst 17 client 7 differed, in
one revised launch. All builds reported 31 cached rows for
that client's differing pair when using automatic calibration.
Independent CPU decoding at the first divergence ranked ID
220 first and 2515 second by 0.003499 logits. Decoding the two
token sequences reproduced both text hashes. Varying arrival
order in a separate native replay returned only the first
choice. The cause of the variation remains unresolved.

### Compare native output tokens

The original one-token workload produced empty streams and
a content parsing error on llama-server `bb4caa754`. For a
separate matched comparison, end every prompt with ID 13
and use the native completion endpoint with returned token
IDs on all three builds. Keep the 2048-token budget and use
`-np 16 --kv-unified -ngl 999 -fa on` on llama.cpp. Run once
per build, timing until every client receives its response.

| Model | Replay outputs | Parent ms | Revised ms | llama.cpp ms |
| --- | ---: | ---: | ---: | ---: |
| 4B | 1 | 488.6 | 31.0 | 89.3 |
| 8B | 1 | 784.0 | 47.6 | 143.9 |
| 4B | 8 | 724.8 | 203.1 | 619.9 |
| 8B | 8 | 1184.4 | 342.3 | 1057.2 |

All 448 GoAI token sequences matched between builds. Of 224
per model, 224 on 4B and 210 on 8B matched llama.cpp.

Fill a pool with sixteen unrelated 64-token prompts and
replay the newest eight together. On the five checkpoints
above, all 40 top tokens agreed with independent scoring.
Maximum total variation was 0.001068. Check source ownership,
copy failure, growth, pressure and live copies separately.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseReplayFullPool$' -count=1 -v
go test ./nlp/gpu -run '^TestMetalPagedDenseTailAcrossLiveSlots$' -count=3
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestPagedReplayProtectsIdleSource$'
```

## Rewind inside a published KV page

Compare `63e5f41e8` with the revised scheduler using Go 1.27.5
and the 19-core M2 Pro. Use the same Qwen3 Q4_K_M checkpoints
and [eight-client replay setup](#recover-the-last-page-on-exact-replay).

On an exact repeat the digest can identify the final page.
After an edit the digest differs, but the slot still knows how
many tokens match. The parent rounded the match down to the
page boundary when no free page remained. A change to just the
last token could require processing all 32 rows again.

Keep the common rows in the dense slot estimate if idle pages
are available. Copy the protected page before overwriting its
suffix. Try growth within the existing budget first and recycle
an unrelated idle page at capacity. Preserve the full-page
fallback on a failed copy. Keep the existing rules for recurrent
state and slot-only caching.

### Change the suffix while holding the prefix constant

Run revision, parent, parent, revision, with 16 slots and a
2048-token unified pool. Prime with one greedy output. For
lengths 64 then 96, test edits of 1, 4, 8 and 16 tokens in turn.
Visit the eight shapes three times and discard the first pass.
Use the preceding initial ID formula. For a suffix of e tokens
replace its first ID with `10000 + 100*j + i`, using zero-based
burst j and client i. Fill the rest with the first e−1 IDs from
array 2 in the [unequal-length sweep](#compare-arrival-timing),
extended with these IDs after its first 17 entries.

```text
9458 877 4291 87 3122 16 18 24712 2075 67649 4691 79 768 1787 1
```

Append a 32-token edit at length 64 and a 33-token edit at
length 96. All those trials request one output after editing.
Finally request eight outputs on four more edits, using
(length, edit) pairs (96, 1), (64, 4), (96, 8), (64, 16).

Measure median milliseconds from earliest send until every
client received the single output. Each row covers eight
measured bursts per build and model.

| Changed tokens | 4B parent → revised | 8B parent → revised |
| ---: | ---: | ---: |
| 1 | 484.7 → 34.8 | 787.5 → 52.0 |
| 4 | 485.8 → 72.8 | 788.2 → 130.2 |
| 8 | 485.6 → 122.9 | 788.0 → 212.3 |
| 16 | 507.1 → 232.3 | 784.1 → 385.4 |

The revision restored the full common prefix in every case.
At a 32-token edit both versions restored the same number
of rows. The 4B median there rose from 483.5 to 512.1 ms in
two bursts per build. On 8B the 33-token edit crossed a page
boundary and fell from 1474.1 to 765.0 ms.

With eight output tokens, median time until everyone received
final text went from 753.2 to 272.3 ms on 4B and from 1262.7
to 464.1 ms on 8B. Median first text went from 582.4 to 97.2 ms
and from 978.3 to 171.0 ms respectively.

With automatic calibration and no explicit pool, context, slot
or speculation settings, run parent and revision once each.
Both builds already restored all common rows. The one-output
median across the first four edit sizes changed from 97.4 to
97.3 ms on 4B and 171.1 to 170.8 ms on 8B. All 704 pairs matched.
The large gains above require pressure on the KV pool.

### Replay and verify

Of 1408 paired streaming responses in the fixed pool, 1407
matched. In 8B burst 16, client 7, one parent launch picked
ID 13. Both revised launches and the other parent launch
picked 1087. Independent CPU decoding ranked 1087 first by
0.000838 logits and decoding both choices reproduced the
response hashes.

Run the edited-tail and exact-replay score tests once per model
on the same five checkpoints as the [full-pool checks](#verify-page-ownership).
All 80 comparisons kept the independent top token. Maximum total
variation was 0.001068. The small Metal fixture checks F16,
Q8 and mixed Q8/Q4 copies against cold logits. The page-table
tests cover growth, pressure warnings, slot-only caching and
recorder failure.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDense(EditedTail|Replay)FullPool$' -count=1 -v
go test ./nlp/gpu -run '^TestMetalPagedDensePrivateTail$' -count=3
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestPagedEditedTailAtCapacity$'
```

### Native control for suffix edits

Run the same sequence of edits through the native completion
endpoint with returned token IDs, using ID 13 for the final
token of each priming prompt. Run revision, parent and
llama-server `bb4caa754` once each with the preceding fixed
pool settings. Report median milliseconds to receive the last
complete response across the four main edit sizes.

| Model | Outputs | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 4B | 1 | 485.6 | 97.1 | 120.2 |
| 8B | 1 | 784.0 | 171.6 | 195.8 |
| 4B | 8 | 756.8 | 273.6 | 648.0 |
| 8B | 8 | 1239.9 | 462.8 | 1115.9 |

Of 704 paired GoAI token sequences, 703 matched. The one
difference occurred on the initial 8B prompt in burst 28,
client 4. The revised server and llama.cpp picked 10964.
CPU replay ranked it 0.006551 logits above the parent token
576. Out of 352 responses per model the revision matched
351 llama.cpp responses on 4B and 345 on 8B.

## Recover prompts after slot rotation

At `e7d674956`, complete KV pages survived slot replacement but
a prompt ending partway through a page could lose up to 31
rows. Even with ample free memory, rotating 32 prompts through
16 slots made a 48-token replay recompute 15 rows per client.

Keep the digest of a dense prompt tail with at least seven rows
in its page. Seven rows can precede the sampling token of an
eight-token prompt. Index the page when a different request
displaces it. A continuing request can still write its own
private page. When the old prompt returns, transfer an idle
partial page to the requesting slot. If generation completed
that page, retain the prompt digest as a second key and copy
the page before writing. Both keys expire on eviction.

Two failures shaped the comparison. Keeping only unfinished
pages missed 31-token prompts after generating four tokens.
A 56-token replay lost its tail on the second rotation when
the new request installed a longer chain. Count the rows that
stay in the original slot when deciding whether to save its tail.

### Automatic replay after displacement

Use the 19-core M2 Pro, Go 1.27.5 and the Q4_K_M files in the
[short Qwen3 sweep](#short-qwen3-prompt-groups). Launch parent,
revision, revision, parent with fresh automatic calibration.
Each selected 16 slots. Send eight simultaneous streaming
requests per burst with prompt caching, temperature zero,
repeat penalty one, EOS ignored and four greedy outputs.

Visit lengths 16, 24, 31, 32, 40, 48, 56, 64 and 80 in order.
For zero-based burst j and client i at length L, use ID
`1000 + 100*j + i`, the first L−2 IDs of the
[128-token sequence](#short-qwen3-suffixes-after-a-shared-prefix)
and ID `100 + 13*j + i`. Repeat the same 72 prompts twice in
order. None of the first visits reported a cache hit.

Measure median milliseconds from earliest send until every
client receives first or final text. Each column covers 28
replay bursts per build at lengths ending inside a page,
eight replay bursts on full pages or 18 cold bursts.

| Qwen3 | Partial first, parent → revised | Partial final | Full page first | Cold first |
| --- | ---: | ---: | ---: | ---: |
| 4B | 316.6 → 46.5 | 385.8 → 120.4 | 29.9 → 29.7 | 625.2 → 630.2 |
| 8B | 531.3 → 74.0 | 646.0 → 198.6 | 47.2 → 47.0 | 1073.8 → 1050.6 |

All 448 partial-page replays on the revision recovered the
full prefix before sampling. The parent stopped at the last
complete page. Of 864 paired responses, 861 matched on text.
All three differences concerned 4B burst 6 client 4, including
the first visit. Both builds produced both answers when the
arrival order varied in native replay. Independent CPU decoding
at output token three ranked ID 8059 first and ID 220 second by
0.002187 logits. Both revised automatic launches picked 8059.

### Storage and cache controls

Repeat with 16 fixed slots, 8192 shared KV tokens, 256 tokens
per request and speculation and calibration off. In a separate
instrumented run, record the committed page count after the last
release. Both Qwen3 models went from 112 to 168 pages of 4.5 MiB
each, an additional 252 MiB committed. The cache and pool limits
are unchanged. Pool allocation grows in slabs, so the change in
committed memory depends on the working set.

For a matched peer comparison use ID 13 for the last input
token on every server. The original inputs produced empty
llama.cpp streams. Run each server once. Use llama-server
`bb4caa754` with `-np 16 -c 8192 --kv-unified -ngl 999 -fa on`.
On partial pages, median first text was 317.8, 45.9 and 83.3 ms
on 4B for parent, revision and llama.cpp respectively. On 8B
it was 531.7, 74.2 and 137.8 ms. Of 216 texts per model the
revision matched 206 llama.cpp responses on 4B and 204 on 8B.
The GoAI builds agreed on 212 and 216 responses respectively.

With the same last ID on 4B, repeat using `--cache-ram 0` and
`--cache-ram 48`. Neither retained the rotating working set.
Median first text went from 627.0 to 632.1 ms with slot-only
reuse and from 632.0 to 628.6 ms with 48 MiB. The large gains
require enough idle cache space to retain the displaced pages.

### Held-out prompt lengths and independent scores

Run the parent and revised automatic server once each on the
[five dense checkpoints](#share-the-first-partial-kv-page).
Visit lengths 12, 22, 29, 45, 57, 79, 91, 112 and 127.
Use ID `3000 + 100*j + i`, then L−2 IDs starting at zero-based
position 17 of the same sequence, then ID 13. Continue cycling
the sequence as needed. Generate eight tokens and visit all
72 prompts three times. Report median milliseconds to first
and final text for all eight clients over 18 replay bursts.

| Checkpoint | First parent → revised | Final parent → revised | Text matches including cold |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 415.9 → 45.4 | 588.9 → 215.6 | 211/216 |
| Qwen3-8B | 702.8 → 73.6 | 994.3 → 361.8 | 216/216 |
| Qwen2.5-Coder-7B | 627.3 → 69.3 | 898.1 → 338.0 | 216/216 |
| Granite-4.2-3B | 371.6 → 43.5 | 537.2 → 203.6 | 209/216 |
| Phi-4 Mini | 374.0 → 44.9 | 544.2 → 209.2 | 216/216 |

The revised builds restored L−1 rows on all 720 replays.
Comparing each replay to its own cold output, the parent
varied six times and the revision three times. Across builds,
12 of 1080 pairs differed, covering six prompts. Use native
token IDs to locate the first divergence, verify the decoded
hashes and score the common output prefix on the CPU.

| Model | Length | Client | First different output | CPU top-two gap | Revised rank on differing visits |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-4B | 45 | 4 | 1 | 0.001130 | 2 |
| Qwen3-4B | 57 | 1 | 2 | 0.000371 | 2, 1, 1 |
| Qwen3-4B | 127 | 4 | 2 | 0.006100 | 1 |
| Granite | 45 | 1 | 5 | 0.011051 | 1, 1, 1 |
| Granite | 112 | 2 | 3 | 0.000008 | 2, 2 |
| Granite | 127 | 7 | 3 | 0.001738 | 1, 1 |

Varying concurrency and arrival order recovered both texts
for five prompts. For Qwen3-4B at 127 tokens, the alternate
output came from another client in the same burst and matched
the original text hash. Score that pair on client 4's prompt.
These close scores do not establish numerical equivalence
between differently scheduled batches.

For a fixed-order test, force another prompt through the only
slot before each of two replays. Check lengths 8, 16, 24, 31,
32, 40, 48, 56, 63, 64 and 80 on all five checkpoints. All 220
logit vectors matched bit for bit at the sampling row and
the following decode. Check that eviction removes both keys
and that a different adapter or parent cannot claim the page.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseDisplacedPromptTail$' -count=1 -v
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestPagedDisplacedPromptTail$'
```

## Extend displaced prompts

An exact replay hides work on the next turn. After rotating
through more prompts than slots, append five IDs to each prompt
and then five more. The parent at `dcb1c98a0` indexed the end
of a displaced prompt but missed it when the input grew.

Use one bit per possible partial length in a 32-row page.
Try longer candidates first, stopping at the best live match.
Verify each candidate against the adapter and preceding page
chain. Transfer a private idle page or copy a published page
before writing. An eviction can leave a stale bit. It cannot
authorize reuse. Check miss cost with all lengths populated.

Measure a second effect separately. When the scheduler counts
only full pages, a short suffix can look too large to collect
peers. Let admission inspect the same candidate lengths without
taking pages. Compare this with a build that changes only the
reservation. The estimate can be conservative on exact replays
because it excludes the final sampling ID.

### Automatic extension sweep

Use the [automatic replay setup](#automatic-replay-after-displacement)
and the same ID formula with lengths 16, 24, 31, 40, 48, 56, 64
and 80. Append `623 13983 3665 25 4156` on visit two and
`488 1144 310 2706 264` on visit three. Each visit covers all
64 prompts before the next begins. Use fresh calibration for
lookup only, parent, parent, lookup only, then two launches
with admission enabled. Each cell gives median milliseconds
to first and final text across all eight clients in 16 bursts.

| Model and visit | Parent | Lookup only | Lookup and admission |
| --- | ---: | ---: | ---: |
| 4B cold | 687.0 / 758.1 | 690.8 / 762.1 | 684.7 / 755.8 |
| 4B +5 | 401.6 / 470.0 | 131.9 / 206.0 | 94.6 / 169.0 |
| 4B +10 | 465.9 / 541.4 | 152.1 / 220.4 | 80.4 / 154.6 |
| 8B cold | 1142.7 / 1265.9 | 1142.5 / 1265.3 | 1142.2 / 1265.1 |
| 8B +5 | 686.0 / 800.1 | 255.5 / 368.4 | 165.1 / 291.1 |
| 8B +10 | 826.8 / 953.0 | 258.5 / 372.3 | 175.1 / 304.2 |

On the first extension both models recovered 28 rows per
request on average on the parent and 44.1 on both variants.
The additional gain at equal reuse is consistent with the
scheduler collecting peers for at most eight outstanding rows.
Pairing launches by ordinal, 767 of 768 response hashes matched
between the parent and the combined change. On 4B the parent
varied at length 64 plus five IDs, client 7. The revised runs
both agreed with CPU replay, which ranked 220 ahead of 279 by
0.000984 logits. On 8B both builds varied on the same cold
56-ID prompt for client 0. CPU replay preferred 319 to 271 by
0.002687 logits. Normalize invalid UTF-8 before comparing the
decoded bytes with the JSON responses.

### Fixed capacity and peer comparison

Use the [fixed setup](#storage-and-cache-controls) with 16
slots, 8192 shared KV tokens and ID 13 ending each original
prompt. Keep the appended IDs unchanged. Run llama-server
build 10566 (`bb4caa754`) with unified KV, full GPU offload
and flash attention. Each cell covers eight bursts in one
launch per model and server, in milliseconds to first and
final text for all eight clients.

| Model and visit | GoAI revised | llama.cpp |
| --- | ---: | ---: |
| 4B cold | 689.6 / 761.6 | 586.7 / 813.7 |
| 4B +5 | 93.7 / 166.9 | 142.0 / 369.5 |
| 4B +10 | 79.8 / 153.3 | 140.9 / 368.8 |
| 8B cold | 1141.6 / 1262.9 | 1075.4 / 1468.3 |
| 8B +5 | 166.1 / 289.2 | 245.2 / 637.5 |
| 8B +10 | 168.0 / 291.7 | 244.5 / 637.2 |

llama.cpp delivered first text sooner on both cold sweeps.
Of 384 texts, 365 matched llama.cpp and 383 matched the GoAI
parent. Treat this as a latency comparison. With 4B and
`--cache-ram 0` or `48`, the parent and lookup-only runs
reported zero recovered rows and no consistent benefit.

### Check extensions against full prefill

Force an unrelated request through the only slot. Compare
restoring the preceding prompt and processing its suffix
with full prefill of the extended prompt. Make the old
generated continuation diverge immediately. Over five
checkpoints and 80 comparisons, greedy IDs agreed and the
largest observed total variation distance was 0.000472.
The 220 exact replay vectors still matched bit for bit.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseDisplaced(Extension|PromptTail)$' -count=1 -v
CGO_ENABLED=0 go test ./nlp/gpu -run '^Test(PagedDisplacedPromptTail|DisplacedPrefixLongestMatch)$'
CGO_ENABLED=0 go test ./nlp/gpu -run '^$' -bench '^BenchmarkDisplacedPrefixMiss$' -benchmem -count=3
```

For a 1024-token miss, median lookup cost in three 300 ms
runs was 9 ns with no hints, 372 ns with three and 3464 ns
with all 25 possible stale lengths. None allocated. This
measures one lookup. A queue scan can perform several.

### Isolate reuse across architectures

Run the [held-out sweep](#held-out-prompt-lengths-and-independent-scores)
with eight output tokens. Append five IDs from position 140
of the cycled sequence, then 40 more starting at 145. Compare
the parent with lookup alone to isolate reuse from scheduling.
Each cell gives median milliseconds until all clients saw
text over nine bursts per build.

| Checkpoint | Cold | +5 | +45 |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 910.0 → 946.2 | 501.4 → 124.3 | 762.8 → 714.4 |
| Qwen3-8B | 1575.7 → 1604.3 | 802.7 → 198.6 | 1301.0 → 1207.6 |
| Qwen2.5-Coder-7B | 1532.3 → 1536.2 | 784.7 → 189.8 | 1258.6 → 1138.4 |
| Granite-4.2-3B | 897.1 → 893.3 | 447.2 → 143.4 | 923.4 → 642.2 |
| Phi-4 Mini | 911.6 → 915.9 | 452.1 → 112.5 | 946.0 → 661.2 |

All 720 follow-up texts matched. Two cold texts differed,
on 4B at length 45 and Granite at 127. Both pairs occurred
in the earlier held-out replay experiment. A longer suffix
reduces the share of prefill that can be skipped. Cold
latency rose by up to 4% in this single-launch comparison.

## Cold Qwen3 prompt batches

The scheduler at `664b16f4a` stopped collecting at eight
remaining rows. A ninth token could send the first arrival
through prefill alone and leave its peers to share the mixed
prompt budget with its decode. Compare collecting first with
also scoring the last input row in the same pass on 4B.
Keep separate scoring on 8B.

Screen lengths 9 through 80 before widening the window.
For example, at 32 tokens with eight 4B clients, collecting
reduced time until everyone saw text from 575 to 462 ms
but raised mean client latency from 369 to 462 ms. At ten
tokens and four 4B clients, collection alone took 98 ms to
reach everyone and joint scoring took 78 ms. Use these single
bursts to select a range for repeated tests.

### Separate fresh prompts and extensions

Try 12 remaining tokens on both cold requests and suffixes
after 128 cached tokens. For 2, 4, 8 and 16 clients, check
lengths 2 through 12 in order with client IDs spaced 16 apart
in `checkQwen3PromptPeers`. Compare each final logit vector
with independent prefill and decode. Repeat on exact replay.

Cold prompts passed. With the cached prefix, the initial
scoring pass changed the greedy token for client 0 of two
at ten tokens on 4B and client 1 of four at eleven tokens
on 8B. Total variation was only 0.000485 and 0.000299.
Keep the suffix limit at eight. Check the original suffix
corpus and the expanded cold corpus on each checkpoint.

```sh
GOAI_TEST_QWEN3_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestQwen3PromptPeers$' -count=1 -v
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestQwen3Prompt(Window|Scoring)$'
```

### Compare client latency

Use the [Qwen3 checkpoints](#short-qwen3-prompt-groups)
on M2 Pro with Go 1.27.5. Start GoAI with fresh automatic
calibration and llama-server build 10566 with 16 slots,
8192 shared KV tokens, full GPU offload and flash attention.
Use cached streaming completions, temperature zero, repeat
penalty one, EOS ignored and four output tokens.

Visit 1, 2, 4, 8 and 16 simultaneous clients, each at lengths
8 through 13 in order. Run three sweeps. For zero-based burst
j across all sweeps and client i, use ID `1000 + 100*j + i`,
the first L−2 IDs of the
[128-token sequence](#short-qwen3-suffixes-after-a-shared-prefix)
and ID 13. Check the cache counters. Include warmup and the
unchanged boundaries in text comparisons. For timing, use
only lengths 9 through 12 in the last two sweeps.

Both revised model tests passed. All 2,288 greedy choices
agreed with independent decoding. Maximum total variation
was 0.002208. The matrix covers 346 cold and 226 cached
inputs per model, each scored at first use and on replay.

Time each client from the earliest send. Take the minimum,
mean and maximum time to first text within each burst and
the maximum time to final text. Report the median of each
across eight bursts per cell in milliseconds. Use one process
per build and model. The first screen allowed cached suffixes
up to twelve rows. Repeat on the final cold-only policy
with a new calibration home. All inputs had zero cached rows.

| Model and clients | Earliest parent → revised | Mean parent → revised | All parent → revised | All llama.cpp | Final parent → revised | Final llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B × 1 | 35.7 → 36.9 | 35.7 → 36.9 | 35.7 → 36.9 | 78.9 | 89.5 → 90.2 | 132.7 |
| 4B × 2 | 68.8 → 49.6 | 68.9 → 49.7 | 69.5 → 49.7 | 80.6 | 139.1 → 121.3 | 168.8 |
| 4B × 4 | 86.6 → 84.3 | 104.3 → 84.4 | 116.4 → 84.5 | 128.4 | 188.8 → 156.7 | 260.2 |
| 4B × 8 | 36.7 → 151.2 | 173.3 → 151.4 | 218.5 → 151.5 | 184.2 | 287.1 → 224.5 | 410.5 |
| 4B × 16 | 71.5 → 306.9 | 291.1 → 307.4 | 425.9 → 307.7 | 322.5 | 499.4 → 418.5 | 586.4 |
| 8B × 1 | 57.5 → 57.9 | 57.5 → 57.9 | 57.5 → 57.9 | 125.2 | 143.8 → 144.9 | 215.1 |
| 8B × 2 | 60.7 → 115.7 | 111.1 → 115.8 | 139.0 → 115.8 | 127.4 | 241.8 → 238.9 | 274.8 |
| 8B × 4 | 99.3 → 162.6 | 163.1 → 162.7 | 197.2 → 162.7 | 229.4 | 319.5 → 284.1 | 448.0 |
| 8B × 8 | 57.9 → 263.5 | 295.6 → 263.7 | 369.3 → 263.9 | 328.7 | 487.4 → 385.5 | 719.7 |
| 8B × 16 | 57.9 → 476.8 | 500.3 → 488.5 | 724.8 → 497.1 | 562.5 | 850.8 → 679.2 | 974.9 |

The earliest client can wait much longer for the group.
Mean latency also rose for 4B with 16 clients and 8B with
two clients. A lone request after a quiet second still skips
collection. The data support faster burst completion within
this range. They do not predict performance on longer prompts.

Of 1,116 texts, 1,114 matched the parent and 1,062 matched
llama.cpp. Both parent differences were on 4B. CPU greedy
decoding matched the revised text in both cases. In burst 79,
client 6 at nine tokens, CPU ranked ID 659 ahead of 16 by
0.000210 logits. llama.cpp agreed with the revision. In burst
17, client 2 at thirteen tokens, CPU ranked ID 220 ahead of
18 by 0.001040 logits. llama.cpp agreed with the parent.
Thirteen tokens falls outside the changed window.

## Grouped attention for short appends

At `f77eec03e`, 15 rows after a long retained prefix could
use [shared prefix attention](perf-notes-shared-prefix.md).
At 16 rows the paged kernel instead staged keys independently
for each query head. A second jump at 33 rows added another
32-row tile. Measure both sides with one sequence. Several
concurrent clients can hide a shortage of GPU work.

On M2 Pro, group four query heads per KV load when the number
of query heads per KV head is divisible by four. Stage 64 rows
in binary16 and accumulate in float32. Each group covers 16
positions. Split the prefix across more threadgroups to keep
the GPU occupied. Bound the partial results by the existing
scratch limit and keep at least 64 prefix keys per partition.

Only change paged F16 at head width 128 with at least 1,024
retained tokens. A second partially filled group can cost more
than it saves. Group 33–48 queries, plus exactly 16 queries with at
least 2,048 retained tokens. Full tiles, short contexts, local
windows that exclude prefix keys and quantized KV retain their
previous dispatch.

### Compare attention kernels

Use Go 1.27.5 on a 19-core M2 Pro. Record four calls per
command buffer and wait for completion. Divide elapsed time
by four. Use 32 query and eight KV heads at width 128, or 16
and four at width 256. Fill a single 8,192-token slab with
zeros and use consecutive positions in the same slot.

Screen prefixes 1,024, 2,048 and 7,936 with query counts
16, 17, 20, 24, 25, 28, 31, 32, 33, 40, 47, 48, 49, 56, 63,
64, 65, 80, 96, 112 and 128. Compare direct attention,
grouped 32- and 64-row tiles and different partition counts.
For the screening grid run candidate, parent, parent, candidate.
Take the median of five measurements after one warmup, then
the median across the two launches. All 14 changed shapes at width 128 improved, with a median
speedup of 1.30×. An experimental width 256 path improved
45 shapes by a median 1.32×. It was excluded after replay. Times below are microseconds per layer.

| Width | Prefix | Queries | Parent | Screen |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2048 | 16 | 555 | 377 |
| 128 | 7936 | 16 | 2024 | 1113 |
| 128 | 7936 | 40 | 3828 | 2752 |
| 256 | 1024 | 33 | 918 | 679 |
| 256 | 7936 | 16 | 3097 | 1329 |
| 256 | 7936 | 40 | 5858 | 4880 |

The width 256 screen changed one of 44 four-token replies on
Qwen3.5-9B-Q4_K_M. Use the single-client protocol below with
a 4,096-token prefix and lengths 15, 16, 17, 24, 32, 33, 40,
48, 57, 63 and 64 for four passes. Pass 3 at 17 tokens
diverged despite matching cache counts. Keep width 256 on
the parent dispatch. All 44 texts matched when replayed with
the final width 128 change alone.

The committed benchmark covers a smaller boundary grid and
includes 15 rows. The correctness test compares nonzero
reordered pages with dense attention to absolute error
0.000002 and checks the recorded kernel, neighboring compact
rows and both inline and buffer-backed slab addresses.

```sh
go test ./backend/metal -run '^TestPagedFlashAttentionReorderedSlabs$' -count=1
go test ./backend/metal -run '^$' -bench '^BenchmarkPagedPromptAppend$' -benchtime=5x -count=2
```

### Single-client continuation

Use the [Qwen3 Q4_K_M checkpoints](#short-qwen3-prompt-groups)
with streaming completions, temperature zero, repeat penalty
one, four outputs, EOS ignored and prompt caching enabled.
Make a 187-ID block using the
[short suffix sequence](#short-qwen3-suffixes-after-a-shared-prefix)
by continuing the cycle to 187. Repeat the block and truncate
to 7,168 IDs. Prime the cache with this prefix and ID 13.

On each turn append a fresh suffix to the original prefix.
For zero-based pass r and length L use ID `1000 + 100*r + L`,
the first L−2 IDs below and ID 13. Include all passes in
response checks. Discard pass zero for timings.

```text
2 5805 15015 271 58 20077 5674 9251 2349 1074 5039 877 4291 87
3122 16 18 24712 2075 37825 33902 36879 2805 72 32814 3359 58659
14784 7025 7 2349 1074 5039 877 4291 87 3122 16 18 24712 2075
37825 33902 36879 2805 72 32814 8 271 32 5805 15141 11 2400
1284 37424 14791 6522 25 74451 11 2979
```

For the initial screen with calibration and speculation off,
one slot and 8,192
unified KV tokens, visit lengths 16, 17, 32, 33, 34, 40,
41, 47, 48, 49, 50, 63 and 64 for four passes. Reverse
the build order between models. All 104 pairs matched on
text and recovered exactly 7,168 rows. At 40 tokens the
median time to first text fell from 197 to 162 ms on 4B
and from 252 to 213 ms on 8B. At 64 tokens the unchanged
4B path went from 228 to 231 ms.

Repeat with fresh automatic calibration on GoAI and with
llama-server build 10566 using one slot, 8,192 unified KV
tokens, full GPU offload and flash attention. Both automatic
GoAI plans selected 16 slots. Send one request at a time.
Visit lengths 15, 16, 17, 33, 34, 36, 39, 44, 48 and 49 in
order for five passes. Rerun the final build after the parent
and peer measurements. Each triple gives median milliseconds to first text
on parent, revision and llama.cpp respectively.

| Suffix | Qwen3-4B | Qwen3-8B |
| ---: | ---: | ---: |
| 15 | 75.2 / 74.3 / 156.7 | 97.8 / 104.6 / 202.9 |
| 16 | 101.9 / 74.2 / 162.1 | 125.2 / 100.8 / 209.1 |
| 17 | 107.1 / 107.0 / 168.8 | 133.7 / 134.4 / 217.0 |
| 33 | 147.1 / 146.8 / 187.2 | 195.6 / 195.1 / 290.3 |
| 34 | 196.4 / 160.6 / 186.9 | 246.6 / 211.8 / 288.8 |
| 36 | 195.9 / 161.1 / 187.0 | 246.7 / 213.6 / 287.8 |
| 39 | 196.2 / 161.5 / 187.7 | 247.2 / 213.6 / 288.7 |
| 44 | 212.5 / 177.5 / 209.3 | 267.8 / 233.2 / 309.1 |
| 48 | 213.4 / 178.4 / 210.2 | 268.5 / 234.3 / 309.9 |
| 49 | 220.4 / 220.0 / 217.3 | 288.4 / 290.7 / 316.7 |

The scheduler can reserve the sampling row, so suffix length
and query count can differ. At 49 tokens on 4B, llama.cpp
still reached first text sooner. The unchanged 15-token path
on 8B rose by 6.8 ms. All 100 final GoAI responses
matched the parent. All three builds recovered exactly 7,168
rows per request. llama.cpp produced a different text on 8B
at length 33 in pass 2. These timings exclude the initial
fill of the prefix and do not measure uncached prefill.

## Cold prompts around 128 rows

At `35fa06b2a`, moving from 128 to 129 input tokens on
Qwen3-4B raised median time to first text from 219 to 302 ms
in a single-slot screen. The scheduler reserved the last
token for decode, so the step occurred at 128 projected rows.
That width qualified for row-major expansion of mapped Q4_K
and Q6_K weights. Without a retained expansion the next
request paid the same cost again.

### Isolate scoring and projection

Use Go 1.27.5 on the 19-core M2 Pro with the
[Qwen3 Q4_K_M files](#short-qwen3-prompt-groups).
Start one slot with 8,192 unified KV tokens and speculation
and calibration off. Send streaming completions one at a time
with caching enabled, temperature zero, repeat penalty one,
EOS ignored and four output tokens. Prime with ID 13. For
length L and zero-based pass r, use ID `1000 + 1000*r + L`,
the first L−2 IDs of the
[short suffix sequence](#short-qwen3-suffixes-after-a-shared-prefix)
continued to 187 IDs and repeated as needed, then ID 13.
Check that each measured request reports zero cached rows.

First change only scoring. Over three passes, visit 64, then
the first two and last two lengths of each eight-row group
from 65 through 128, then 129. Exclude the first pass from
timings. Including the sampling row helped inside most tiles
but starting a new pair of eight-row tiles could cost more
than decoding separately. On 4B, scoring 128 rows together
raised latency from 219 to 288 ms. This moved the expansion
cost one token earlier.

Next keep sampling separate. Compare 64-row prompt chunks,
direct quantized projections and the parent at 129, 193,
257, 321, 385 and 449 tokens, again for three passes. At
129 tokens on 4B these took 237, 226 and 311 ms respectively.
At 449 tokens the parent led at 740 ms versus 778 and
801 ms. Limit the projection change to exactly 128 rows.

Use direct projection on M2 Pro when the caller permits half
precision, weights use scratch storage and there are at least
2,048 inputs. Direct slices share a single activation pack.
Preserve cached expansions. For mapped Qwen3 with paged F16
KV, include the sampling row on fresh 66–128 token prompts
unless the length is one past a multiple of 16. Keep drafts
and appends on their existing sampling policy.

### Cross-check the boundary

Run the combined revision then the parent on the
[five dense checkpoints](#share-the-first-partial-kv-page)
and Qwen3.5-9B-Q4_K_M. Visit lengths 127, 128, 129 and 130
in order for four passes. All 96 paired texts matched.
Medians for 129 tokens after the first pass follow in ms.

| Model | Parent | Revised |
| --- | ---: | ---: |
| Qwen3-4B | 295.8 | 217.7 |
| Qwen3-8B | 408.7 | 367.5 |
| Phi-4 Mini | 248.8 | 201.2 |
| Granite-4.2-3B | 258.3 | 195.9 |
| Qwen2.5-Coder-7B | 387.2 | 365.3 |
| Qwen3.5-9B | 391.8 | 369.9 |

Check aligned 1,024- and 4,096-output projections against
independent eight-row calls, including a guard past the
output. Confirm one activation pack and repeat the existing
retained-weight checks. For each of 60 changed scoring lengths
on each Qwen3 model, compare the scored prompt and exact
replay with standalone decode after prefill. All 240 greedy
choices matched. Maximum total variation was 0.000588.

```sh
go test ./backend/metal -run '^TestMapped(PrefillSharedPack|BatchProjectionCache.*)$' -count=1
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestQwen3SecondPromptTile$'
GOAI_TEST_QWEN3_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestQwen3SecondTileScores$' -count=1 -v
```

### Automatic cold prompt comparison

Repeat with fresh automatic calibration on GoAI. Each launch
selected 16 slots. Run revision then parent on 4B and reverse
the order on 8B. Use llama-server build 10566 (`bb4caa754`)
with full GPU offload, flash attention, one slot and 8,192
unified KV tokens. These are single-client measurements.

Visit 64, 65, 68, 72, 76, 81, 84, 93, 97, 102, 109, 113,
116, 124, 127, 128, 129 and 130 tokens for four passes.
Report median milliseconds to first and final text after
the first pass. The scoring rows pool 33 requests per build
at the eleven changed lengths through 128. The 129-token
rows isolate the projection change. Controls pool the six
remaining lengths.

| Qwen3 and inputs | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: |
| 4B scoring | 194.4 / 249.1 | 179.8 / 235.1 | 225.4 / 280.6 |
| 4B 129 | 299.6 / 352.9 | 219.7 / 272.9 | 274.5 / 330.2 |
| 4B controls | 177.3 / 231.8 | 176.8 / 231.0 | 224.7 / 280.5 |
| 8B scoring | 324.3 / 411.6 | 303.1 / 391.4 | 415.3 / 508.2 |
| 8B 129 | 405.4 / 491.6 | 369.1 / 455.4 | 503.5 / 596.6 |
| 8B controls | 292.0 / 379.1 | 291.8 / 379.2 | 414.9 / 507.9 |

All three servers reported zero cached tokens on the sweep.
All 144 paired responses matched the GoAI parent. Of these,
141 matched llama.cpp. The peer differences occurred twice
at 127 tokens on 4B and once at 113 on 8B. These timings
exclude startup. Direct projection rounds activations to
binary16, so other prompts can change near a tied decision.

## Edits after slot rotation

At `ac6db8a1f`, extending an unchanged prompt could recover
its last partial page after slot rotation. Changing one token
inside that page invalidated its digest. A live slot could
compare token IDs up to the edit. After displacement, the
server often stopped at the previous 32-row boundary.

For dense paged attention, use the chained digest of the
first eight IDs of a page as a secondary index. The parent
chain includes the adapter mix. Compare up to 24 remaining
IDs and stop at the first difference. Keep exact keys for
all branches and one candidate per start. If several branches
share the same start, a lookup can miss a better partial match.
Evicting an older branch must leave the new hint intact.

Index complete pages when published and partial pages when
displaced. Verify a displaced partial page against the original
digest before indexing its live IDs. Transfer an idle private
page or copy a complete page before writing. Keep the existing
match if no private copy fits. The scheduler uses the same
estimate without taking ownership. The last sampling row must
still run, even on an exact hit.

### Measure the index cost

The host retains up to 24 token IDs per indexed page until
eviction. Copy the IDs to avoid retaining an entire prompt
through a slice. No extra KV page is reserved for the index.
On a 19-core M2 Pro with Go 1.27.5, replacing a hint in a
256-key map cost 137 ns and allocated 240 bytes. This excludes
map growth. Median miss and 29-row hit times were 96 and
100 ns with no allocations over three 300 ms runs.

```sh
CGO_ENABLED=0 go test ./nlp/gpu -run '^$' -bench '^BenchmarkPagedEditIndex$' -benchmem -count=3 -benchtime=300ms
go test -race ./nlp/gpu -run '^Test(PagedEditSharedStart|PagedDisplacedPromptTail|DisplacedPrefixLongestMatch)$' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseDisplaced' -count=1 -v
```

### Compare independent conversations

Use the [Qwen3 checkpoints](#short-qwen3-prompt-groups)
with fresh automatic calibration. Launch revised, parent,
parent, revised on 4B and reverse the order on 8B.
Send eight simultaneous streaming completions per burst
with caching, temperature zero, repeat penalty one, EOS
ignored and four outputs.

Visit lengths 16, 24, 31, 32, 48, 56, 64, 80, 95, 96, 127 and
128. For zero-based burst j and client i at length L use ID
`3000 + 100*j + i`, the L−2 IDs starting at position 17 of
the [cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
and ID 13. Visit all 96 prompts before the next wave. In
wave one, change ID L−3 to `21000 + 10*j + i`. In wave two,
start from the original and change ID L−7 to
`22000 + 10*j + i`. Positions start at zero.

Measure median milliseconds from earliest send to first
and final text for all eight clients. Compare against
llama-server build 10566 with 16 slots, 8,192 unified KV
tokens, full GPU offload and flash attention. Each GoAI
cell covers 24 bursts and each peer cell covers 12.

| Qwen3 and visit | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: |
| 4B cold | 949.1 / 1015.5 | 931.7 / 995.6 | 793.7 / 1021.3 |
| 4B L−3 | 551.3 / 621.2 | 56.8 / 131.9 | 93.6 / 321.6 |
| 4B L−7 | 558.7 / 628.5 | 105.9 / 181.0 | 144.1 / 376.0 |
| 8B cold | 1512.8 / 1637.7 | 1508.1 / 1630.9 | 1462.8 / 1856.3 |
| 8B L−3 | 938.6 / 1053.3 | 107.1 / 231.7 | 146.6 / 543.9 |
| 8B L−7 | 945.1 / 1067.7 | 188.0 / 312.4 | 250.7 / 648.5 |

The revised server and llama.cpp processed only the last
three or seven rows. The parent processed 26.4 rows per
request on average in both waves. On cold prompts all
servers reported zero hits and llama.cpp led on first text.
The large speedups require a retained page with a matching
start. The peer comparison used a fixed pool while GoAI
selected 16 slots automatically.

### Check the first differing decision

The revised launches agreed on all 576 texts. Pairing by
launch order, 1,149 of 1,152 matched the parent. All three
differences also occurred between parent launches, each in
wave two. The first revised launch matched 559 of 576 peer
responses. Replay the three prompts independently on the CPU
using QuantQwen3 and compare four-token decoded text hashes.

| Model, burst, client | CPU and revised text agree | CPU top two IDs | Logit gap | Output position |
| --- | --- | --- | ---: | ---: |
| 4B, 9, 1 | yes | 279, 8059 | 0.001536 | 1 |
| 8B, 3, 3 | yes | 15, 24 | 0.001034 | 3 |
| 8B, 7, 1 | no | 1760, 13 | 0.001389 | 2 |

On the third prompt, choosing 13 after 576 and resuming
greedy CPU decoding reproduced the revised response. It
also matched llama.cpp and the second parent launch.
The CPU preferred 1760. Batch-dependent numerical differences
can change close greedy decisions.

### Held-out edits and independent scores

Use the [dense checkpoints](#share-the-first-partial-kv-page)
below with one fixed launch per build, calibration and
speculation off, 16 slots, 8,192 shared KV tokens and 256
per slot. Request eight output tokens. Repeat the same
three waves at lengths 23, 30, 51, 61, 83, 94, 115 and 126.
Change positions L−5 and L−10. Each cell reports the median
time until all clients saw text over eight bursts in ms.

| Checkpoint | Cold parent → revised | L−5 | L−10 |
| --- | ---: | ---: | ---: |
| Phi-4 Mini | 1092.0 → 1085.1 | 415.5 → 92.1 | 433.8 → 161.1 |
| Granite-4.2-3B | 1069.3 → 1065.0 | 434.8 → 93.7 | 428.1 → 163.4 |
| Qwen2.5-Coder-7B | 1890.3 → 1886.9 | 725.8 → 157.3 | 753.8 → 275.2 |

Of 576 responses, 575 matched. At length 115 in wave two,
client 2 on Granite matched independent CPU decoding on
the revision. CPU ranked ID 9622 above 7515 by 0.003748
logits at output six. Continuing from 7515 reproduced the
parent text.

For a fixed-order comparison on all five checkpoints, force
a different request through the only slot. Compare the edit
and one further decode against independent full prefill.
Include edits on the first page, full and partial final
pages, and an earlier page of a 257-token prompt. Generation
can finish a page, allowing reuse of the previous sampling
row on an extension. Verify its token before crediting it.
All 140 edit and 80 extension comparisons agreed on greedy
choice. The largest total variation distance was 0.000869.

## Competing page branches

At `b33910a26`, [edits after slot rotation](#edits-after-slot-rotation)
could recover a page when each conversation had a distinct
opening. If several branches shared the preceding pages and
first eight IDs of the next page, a newer branch replaced
the previous hint. Exact keys survived but an edit could
send the server back to the shared opening.

Keep the resident pages for each start in lexicographic
order by their remaining IDs. All suffixes with a given
prefix are contiguous. Binary search locates the insertion
point, so comparing its two neighbors suffices to find a
longest match. Keep the existing live match when equally
good. Eviction removes the specific page by identity. Shrink
a large pointer array when only a quarter remains in use.

Concurrent requests can also compute two physical copies of
the same parent before either publishes it. Only one owns
the complete-page index entry. A test with two such parents
recovered 10 of 21 reusable rows on the second branch even
after sorting. Save the parent digest in the slot and
recompute the chained tail digest before indexing. This
recovers both branches without requiring their parent pages
to have the same physical address.

### Measure the cost of competing branches

On a 19-core M2 Pro with Go 1.27.5, keep the first eight
IDs fixed and vary ID nine. Change the 30th ID and cycle
through the branches. For writes, insert a distinct page
near the middle and remove it. Take the median of three
150 ms runs in nanoseconds per operation.

| Branches | Lookup | Insert and remove |
| ---: | ---: | ---: |
| 1 | 122 | 288 |
| 8 | 140 | 328 |
| 64 | 164 | 363 |
| 1024 | 184 | 491 |
| 8192 | 192 | 1224 |

Lookup allocated nothing. The write benchmark allocated
400 bytes for the page record and hint. The bucket also
needs a slice and one pointer per entry plus spare capacity.
Inserting and removing can move a linear number of pointers.
These costs are in addition to the KV itself.

Compare the index with a full scan over 257 mixed-length
branches. Insert and remove in independently shuffled orders.
Check exact suffixes, earlier and later token values and
truncated queries. Verify that no bucket survives the last
eviction.

```sh
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestPagedEdit' -bench '^BenchmarkPagedEditBranches$' -benchmem -count=3 -benchtime=150ms
go test -race ./nlp/gpu -run '^TestPagedEdit|^TestPagedDisplaced|^TestDisplaced' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseDisplacedBranches$' -count=1 -v
```

### Rotate branches through fewer slots

Use the [automatic edit protocol](#compare-independent-conversations)
with fresh calibration on Qwen3-4B and 8B. Keep the 16 slots,
eight simultaneous clients and four output tokens. Visit lengths
20, 24, 31, 32, 52, 56, 63, 64, 84, 95, 96 and 128 in order.
Use first ID `3000 + 100*j` for all clients in burst j. Change
the ninth ID of the last page to `10000 + 10*j + i` for
client i. Retain the same later edits at L−3 and L−7.
This ensures that all eight branches initially share a key.
Even the first visit can share work across those clients.

First isolate the sorted lookup. Run two launches per build
in opposite order, pooling 24 bursts per wave. Median ms
until all clients saw first text at L−3 fell from 309.4 to
57.8 on 4B and from 524.0 to 105.9 on 8B. At L−7 it fell
from 311.5 to 104.5 and from 521.1 to 187.1 respectively.
A separate test then exposed the duplicate-parent case.
Rerun the final policy with the slot digest in a fresh process
on each checkpoint.

For the score test on the [five dense checkpoints](#share-the-first-partial-kv-page),
reserve all eight slots before publishing any pages. Use
lengths 24, 32, 63 and 88. Displace every slot and edit the
fifth token from the end. Visit branches in reverse order.
Compare the edited prompt and one more decode with full
prefill. All 320 greedy choices agreed. The maximum total
variation distance was 0.001234.

### Final branch results

The table gives median milliseconds until all clients saw
first and final text. Each parent cell covers 24 bursts.
The final build and llama-server build 10566 each cover 12.
The peer used 16 slots, 8,192 unified KV tokens, flash
attention and full GPU offload. GoAI used automatic plans.

| Model and wave | Parent | Revised | llama.cpp |
| --- | ---: | ---: | ---: |
| 4B first visit | 426.3 / 498.8 | 416.7 / 489.4 | 793.9 / 1021.8 |
| 4B L−3 | 309.4 / 382.8 | 56.8 / 130.8 | 95.5 / 326.5 |
| 4B L−7 | 311.5 / 385.1 | 104.4 / 177.9 | 142.9 / 372.4 |
| 8B first visit | 777.5 / 907.3 | 762.6 / 881.5 | 1459.6 / 1851.1 |
| 8B L−3 | 524.0 / 645.7 | 106.8 / 229.7 | 151.8 / 557.4 |
| 8B L−7 | 521.1 / 650.9 | 189.3 / 311.7 | 251.8 / 654.6 |

GoAI reported within-burst sharing on the first visit.
llama.cpp reported zero hits there. On both edited waves
the revision and peer recomputed only three or seven rows.
The parent recomputed 17.8–19.3 rows on average.

The final build matched all 576 texts from the first parent
launch and 574 from the second. It matched 556 llama.cpp
responses. Both parent differences were first visits on 4B
at length 56. Independent CPU replay selected ID 17 for
output two on clients 4 and 7. The runner-up was 11 by
0.003085 logits and 13 by 0.000875 respectively. Continuing
from each runner-up reproduced the other text. The final
build selected 11 and 17 respectively.

### Change the branch and edit positions

Use the [held-out edit settings](#held-out-edits-and-independent-scores)
at lengths 23, 29, 53, 60, 85, 94, 119 and 125. Share ID
`3000 + 100*j` across clients. Put ID `10000 + 10*j + i`
at the eleventh position of the final page. Change positions
L−5 and L−10 as before. Each cell covers eight bursts and
measures time until all clients saw first text in ms.

| Model | First visit parent → revised | L−5 | L−10 |
| --- | ---: | ---: | ---: |
| Phi-4 Mini | 348.3 → 336.9 | 258.2 → 92.6 | 234.5 → 161.9 |
| Granite-4.2-3B | 348.7 → 349.2 | 242.1 → 92.9 | 236.8 → 161.7 |
| Qwen2.5-Coder-7B | 591.5 → 611.7 | 406.7 → 160.6 | 400.3 → 289.9 |

Of 576 held-out texts, 574 matched. On the first Coder visit
at length 60, client 5, CPU replay matched the parent.
It ranked token 90 above 13 by 0.000626 logits at output
two. Continuing from 13 reproduced the revised response.
The initial Phi replay used the wrong context limit.
[Matching the rotary profile](#replay-the-phi-decision)
reproduced both texts. First-visit latency rose by
3.4% on Coder in this single launch.

### Replay the Phi decision

For the Phi-4 Mini L−5 edit at length 119, client 3, the
original CPU comparison kept the checkpoint context of
131,072. The HTTP server had 256 tokens per slot. This
crossed the LongRoPE threshold of 4,096. Set the CPU
model's context before allocating the cache, as described
in the [context check](inference-correctness.md).

The first token can be a space (220) followed by 30459,
or a single token (55110) encoding both. They render the
same opening. With a fixed budget of eight outputs, the
single token leaves room for one more token at the end.
The following values give logit 55110 minus logit 220.

| Path | Context | Gap | First token |
| --- | ---: | ---: | ---: |
| CPU, original comparison | 131072 | −0.130126 | 220 |
| CPU, matched | 256 | +0.004257 | 55110 |
| Metal, 118 prompt rows | 256 | −0.001116 | 220 |
| Metal, 96 then 22 rows | 256 | +0.000111 | 55110 |

All four runs used the same final sampling ID 13. Both
Metal schedules started empty. This reproduces the token
flip without any restored pages. The matched CPU output
agreed with the old parent. A repeat of the edited HTTP
burst also produced the parent text on both builds.
Compare distributions and the top-two margin when the
greedy choice can change with projection width.

```sh
GOAI_TEST_PHI4_MINI_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestPhi4MiniPrefillContext$' -count=1 -v
```

## Nested prompt prefill

At `957b80b3f`, different prompt lengths could prevent
sharing beyond the last complete page even when all prefixes
formed a single chain. Exclude each request's sampling row
before comparing. When every shorter prefix matches the
beginning of the next one, a dense causal model can recover
the earlier rows from the longest prefill. Each client still
scores its own final ID.

Use the existing sorted prefix order and adjacent matches.
Apply this only when all requests are eligible, share the
same current position and differ in length by less than
one page. The shortest prefix must span a complete page
and at least eight rows of its current partial page.
Keep the existing policy for equal lengths, distinct
branches, blocked leaders, recurrent state, drafts,
preemption and models without the measured page fork policy.
A first screen that included shorter prompts gave inconsistent
results. At 16 shared rows, one 4B burst went from 152 to
198 ms until all clients saw text.

### Compare with independent prefill

Queue eight prompts in order of length offsets 2, 4, 0,
7, 5, 3, 6 and 1. For a shortest prefix of 40, 56, 60,
80 or 120 rows, give every client the same opening and
use ID 13 for sampling. Verify each reused length and
compare the first scores with independent prefill and decode.
On the [five dense checkpoints](#share-the-first-partial-kv-page),
all 200 greedy choices agreed and maximum total variation
was 0.001270. The 60-row case crosses a page boundary.

```sh
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestNestedPromptPlan$'
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNestedPrompts$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedPrompts$' -benchtime=4x
```

### Isolate arrival order

On M2 Pro with Go 1.27.5, run the prequeued benchmark with
the parent scheduler and the revision, then reverse the order.
Use the same benchmark source in both builds. A burst has
eight clients, offsets zero through seven, and one output.
Vary the first input ID on every iteration. Report the mean
of four iterations from the second process for each build.
The first 4B parent process included a 700 ms first case.
Count actual prefill rows and require prefill plus reused
rows to equal the sum of all prefixes.

| Shortest prefix | Rows parent → revised | 4B ms | 8B ms |
| ---: | ---: | ---: | ---: |
| 56 | 252 → 63 | 482.5 → 145.3 | 787.1 → 236.1 |
| 80 | 220 → 87 | 414.0 → 177.6 | 679.4 → 298.7 |
| 120 | 316 → 127 | 587.9 → 227.0 | 948.1 → 384.0 |

### Live arrivals

Use the [Qwen3 checkpoints](#short-qwen3-prompt-groups)
with fresh automatic plans, 16 slots and eight simultaneous
streaming clients. Enable caching, set temperature zero and
repeat penalty one, ignore EOS and request four outputs.
Visit shortest prefix lengths 40, 44, 48, 52, 56, 72, 80,
88, 104, 112 and 120 twice. For zero-based pass r, length
index j, length L and client i, start with
`3000 + 100*(20*r+j)`. Append L+i−1 IDs from zero-based
position 17 of the [cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
and sampling ID 13.

Screen revision, parent, parent, revision on 4B and reverse
the order on 8B. Then repeat on the final build after adding
the output-space and request eligibility checks. Compare to
llama-server build 10566 with 16 slots, 8,192 unified KV
tokens, flash attention and full GPU offload. Report median
ms from earliest send to first and final text for all eight
clients. Pool 44 bursts per parent and screen, 22 per final
and peer. Late arrivals sometimes miss the shared pass.

| Model | Parent | Screen | Final | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 4B | 249.4 / 324.9 | 202.4 / 275.2 | 211.9 / 286.5 | 1080.3 / 1309.7 |
| 8B | 411.2 / 535.2 | 361.8 / 486.6 | 303.6 / 427.8 | 1983.8 / 2376.7 |

GoAI reported within-burst sharing. The peer reported zero
cached rows. The median of mean client times to first text
fell from 237.6 to 203.3 ms on 4B and 397.9 to 303.4 ms on
8B. Neither comparison describes unrelated prompt batches.

Repeat once per build with fixed 16 slots, 8,192 unified KV
tokens, 256 tokens per slot, calibration and speculation off.
Use eight outputs and two passes at 43, 50, 59, 76, 86, 109
and 117 rows. Median time to first text for all clients
went from 262.7 to 175.2 ms on Phi-4 Mini, 232.0 to 186.6
on Granite-4.2-3B and 450.2 to 355.6 on Qwen2.5-Coder-7B.

### Check the differing texts

The final Qwen3 build matched 350 of 352 texts in the first
parent run, 351 in the second and 345 from llama.cpp. The
fixed-slot comparisons matched 335 of 336. Independent CPU
replay preferred the first parent answer for 4B at L=104
and the revision for 8B at L=40 and Granite at L=86. The
smallest CPU top-two gaps along those continuations were
0.003306, 0.000004 and 0.001840 logits respectively. The
two 4B parent launches also differed at L=104. These small
margins warrant separate score and text checks.

## Interleaved nested prompts

At `ac7873ff7`, [nested prompt prefill](#nested-prompt-prefill)
required every running request to be part of a single chain.
Two unrelated chains disabled the optimization for both.
In the sorted list, a zero reusable prefix separates groups
that cannot share any work. Select a leader independently
within each eligible group. Retain ordinary sharing for
other groups, including forks that diverge before sampling.

### Separate planning from collection

Use a 19-core M2 Pro, Go 1.27.5 and the
[Qwen3 Q4_K_M checkpoints](#short-qwen3-prompt-groups).
Submit eight simultaneous streaming completions. Enable
prompt caching, set temperature zero and repeat penalty one,
ignore EOS and generate four tokens. Use 16 slots and 8,192
unified KV tokens, with 256 per slot. Disable calibration
and speculation for the fixed runs.

Visit shortest prefix lengths 44, 48, 56, 60, 80, 88, 112 and
120 twice. For zero-based pass r, length index j, length L
and client i, use first ID `3000 + 100*(20*r+j) + i%G`
for G independent groups. Append `L + floor(i/G) − 1` IDs
from position 17 of the
[cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
then ID 13 for sampling. Use G=2 unless stated otherwise.
Time each client from the earliest send, then take medians
across bursts.

Run collection plus planning, parent and planning alone
in separate processes. Median milliseconds until all clients
received text across 16 bursts follow.

| Model | Parent | Planning only | With collection |
| --- | ---: | ---: | ---: |
| 4B | 354.5 | 355.2 | 283.0 |
| 8B | 750.2 | 586.1 | 467.0 |

The first collection experiment delayed the earliest client
of eight unrelated 4B requests from 207 to 836 ms. Batching
all eight changes the time to finish a projection even when
the timer itself is short. Restrict collection to fresh
cache-enabled inputs on the measured dense models of 41–128 tokens with budget for
two prompts of that length. Require a previous burst that
shared a page or a matching first page in the current queue.
A single request after a quiet second still starts immediately.
Allow 500 µs initially. Extend to 3 ms from first submission
only with at least three requests and a matching pair in
the current queue. Stop collecting at eight or the slot limit.

### Automatic screen with two groups

Repeat the fixed inputs above with fresh GoAI calibration.
Launch revision, parent, parent, revision on 4B and reverse
the order on 8B. All selected 16 slots. Use llama-server
build 10566 with 16 slots, 8,192 unified KV tokens, flash
attention and full GPU offload. Report median milliseconds
over 32 bursts on each GoAI build and 16 on the peer.
First, mean and last summarize time to first text within
each burst. Finish measures the last client's final text.

| Model and build | First | Mean | Last | Finish |
| --- | ---: | ---: | ---: | ---: |
| 4B parent | 208.9 | 322.4 | 392.4 | 471.6 |
| 4B revised | 341.3 | 341.6 | 341.8 | 420.9 |
| 4B llama.cpp | 991.4 | 991.9 | 992.5 | 1223.3 |
| 8B parent | 309.8 | 559.8 | 597.5 | 735.7 |
| 8B revised | 452.8 | 453.0 | 453.3 | 578.6 |
| 8B llama.cpp | 1816.9 | 1817.8 | 1818.7 | 2212.8 |

Earlier arrivals waited longer on both models and the 4B
mean rose by 6%. The revision reached all clients sooner.
The peer reported no cached tokens. GoAI shared work within
each burst. All 512 paired GoAI texts matched. The first
revised launch matched 250 of 256 peer texts.

### Prequeue both groups

Give eight clients offsets 0, 0, 1, 1, 2, 2, 3 and 3.
Alternate the first ID between groups and change it on every
iteration. Submit all requests before starting the scheduler.
Compare the original and revised prefix planners with the
same benchmark and admission code. Run original, revised,
revised, original. With all eight already waiting the timer
does not apply. Report mean ms for four iterations from
the second process and count prefill rows per burst. Each
client generated one token.

| Shortest prefix | Rows parent → revised | 4B ms | 8B ms |
| --- | ---: | ---: | ---: |
| 56 | 268 → 118 | 519.2 → 233.6 | 835.8 → 392.0 |
| 80 | 268 → 166 | 495.5 → 337.3 | 800.9 → 523.1 |
| 120 | 396 → 261.2 | 762.6 → 491.4 | 1203.6 → 793.2 |

Use the [five dense checkpoints](#share-the-first-partial-kv-page).
For the two-group score test submit offsets 1, 3, 2, 1,
3, 0, 0 and 2 at shortest lengths 44, 56, 62, 80 and 120.
Check every reused length and compare each client's first
scores with independent prefill and decode. Include the
original single-chain cases. All 400 greedy choices agreed.
Maximum total variation was 0.001436.

```sh
go test -race ./nlp/gpu -run '^TestNestedPrompt|^TestQwen3.*Window|^TestDenseSharedPageWindow' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNestedPrompt(s|Groups)$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedPromptGroups$' -benchtime=4x
```

### Confirm on held-out families and unrelated requests

The first screen enabled the collection window on Qwen3
only. With planning alone, Phi-4 Mini rose from 355 to
392 ms and Qwen2.5-Coder from 613 to 677 ms to reach all
clients. A separate reverse-order experiment compared
planning alone and planning with collection. GPU activity
did not consistently meet the idle threshold during that
experiment. Exclude its timings from the tables.

Enable the same evidence check on models with the measured
first-page fork policy. Repeat after three GPU utilization
samples below 5% before each process. For Qwen3, compare
one final automatic launch per model with the two parent
launches above. For the other three models use the fixed
settings, eight output tokens and shortest lengths 41,
53, 62, 76, 85, 110 and 117. Run revision then parent
once each. Use two passes in all cases.

| Model | Earliest parent → final | Mean | All clients | Finish |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 208.9 → 280.6 | 322.4 → 280.8 | 392.4 → 281.0 | 471.6 → 353.6 |
| Qwen3-8B | 309.8 → 454.0 | 559.8 → 454.3 | 597.5 → 454.6 | 735.7 → 579.4 |
| Phi-4 Mini | 203.5 → 278.5 | 280.9 → 278.8 | 329.6 → 279.0 | 494.2 → 447.2 |
| Granite-4.2-3B | 235.5 → 275.5 | 313.4 → 275.8 | 370.8 → 276.0 | 533.8 → 435.1 |
| Qwen2.5-Coder-7B | 356.7 → 494.4 | 500.8 → 494.6 | 638.5 → 494.7 | 904.3 → 765.4 |

Repeat the fixed 4B control with four outputs. For one group
the last client's first text went from 199 to 181 ms. For
four pairs it went from 682 to 532 ms but the earliest client
waited 531 ms versus 171 ms. With eight independent inputs,
time to reach everyone was effectively unchanged at 1,059
versus 1,058 ms. Mean latency rose from 867 to 934 ms in
that single process pair. The scheduler did not record any
shared rows there.

All 976 final response texts matched the corresponding first
parent launch, including the three controls. Two Granite
responses differed in the earlier planning-only screen.
CPU replay agreed once with each build, with first-token
margins of 0.002429 and 0.000476 logits. Arrival order can
change batch widths and close greedy decisions.

## Nested groups behind a cached header

At `2d6669705`, [interleaved groups](#interleaved-nested-prompts)
could share prefill when their first tokens differed.
Prepending a common cached system prompt joined the groups
because the sorted planner saw a positive shared length.
That header could no longer advance any request.

Track the minimum position among participants in prefix
reuse. Treat adjacent matches through that position as zero
for planning. This preserves longer matches and ignores
requests that opted out. A participant missing part of the
header keeps it available as a potential fork.

For the measured dense models, apply the 41–128 row collection
range and the two-prompt budget check after estimating reuse.
Require the waiting pair to match through 32 more rows beyond
the estimated hit before extending the collection deadline.
Limit total input length on this path to one 512-row tile to
bound comparisons under the queue lock. The 500 µs initial
and 3 ms extended deadlines still start at first submission.

### Isolate the header effect

Use a 19-core M2 Pro, Go 1.27.5 and the
[interleaved prompt protocol](#separate-planning-from-collection)
with two groups and four output tokens. Prepend the first H
IDs of the [cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
to every prompt. Continue the sequence to 187 and repeat
that block when necessary. Prime each server with the header
and ID 13 before the timed bursts. Use H=64 for the fixed
screen. Visit all eight shortest suffix lengths in order
twice per process.

In the first 4B process pair, changing only the shared-length
comparison reduced median time until every client saw text
from 405 to 379 ms on pass one and 401 to 357 ms on pass two.
Then run the combined policy followed by the parent. On 4B
the two medians fell from 382 and 394 ms to 287 and 311 ms.
On 8B they fell from 613 and 675 ms to 457 and 499 ms.
All 256 combined-policy responses matched the parent.

### Exercise the transition between slabs

Use the [five dense checkpoints](#share-the-first-partial-kv-page)
with eight slots of 512 tokens. Run the existing interleaved
score test both without a header and with a primed 64-token
header. Request offsets 1, 3, 2, 1, 3, 0, 0 and 2 at shortest
suffixes of 44, 56, 62, 80 and 120. Keep the same decoder
across lengths to exercise pool growth.

The first version failed the 120-row case on both Qwen3
models. Client 2 could reuse only 160 of the expected 186
rows. The initial slab had no free page. The pool could
grow, but a follower only recycled an idle page at the hard
capacity limit. It fell back to the full page boundary and
had to acquire a page to recompute the omitted rows anyway.

For a missing writable page, try the existing pool reservation
before copying. Preserve the hard-capacity recycling path.
Under allocation pressure or if the slot already has a
destination, keep the fallback. Growth may commit the next
slab earlier. The configured pool limit is unchanged.

After this change all 400 first-token choices matched
independent prefill and decode. The largest total variation
distance was 0.001436. Also check a full initial slab with a
single page of remaining capacity. Compare the next logits
of the leader and follower on F16, Q8 and mixed Q8/Q4 caches.

```sh
go test ./nlp/gpu -run '^TestMetalForkGrows$|^TestPagedForkIdleVictim$'
go test -race ./nlp/gpu -run '^TestNestedPrompt|^TestDense(Cached|Shared)PageWindow' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNested(CachedHeader|PromptGroups)$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedCachedHeader$' -benchtime=4x
```

### Prequeued and live results

Prequeue two groups of four behind 64 cached tokens.
Use the [interleaved benchmark](#prequeue-both-groups)
with the original planner and the final build in revised,
parent, parent, revised order. Report the four-iteration
mean from the second process of each build. The row counts
exclude the header and sampling IDs.

| Shortest suffix prefix | Rows parent → revised | 4B ms | 8B ms |
| --- | ---: | ---: | ---: |
| 56 | 268 → 118 | 522.7 → 225.3 | 833.8 → 379.5 |
| 80 | 268 → 166 | 506.3 → 335.6 | 811.8 → 525.4 |
| 120 | 396 → 246 | 781.0 → 458.7 | 1217.6 → 739.5 |

Repeat the HTTP sweep with H=128. Use fresh automatic
calibration, which selected 16 slots. Screen the scheduler
change before the allocation fix in revised, parent, parent,
revised order on 4B and reverse the order on 8B. Also run
llama-server build 10566 with 16 slots, 8,192 unified KV
tokens, full GPU offload and flash attention. Repeat once
per model after the allocation fix. Parent cells cover 32
bursts and final and peer cells cover 16. Times in ms start
at the earliest send. Take medians across bursts of the
earliest, mean and latest client times to first text and
the last client time to final text.

| Model and build | Earliest | Mean | All clients | Finish |
| --- | ---: | ---: | ---: | ---: |
| 4B parent | 233.9 | 318.5 | 419.5 | 489.3 |
| 4B final | 288.1 | 294.4 | 333.0 | 406.0 |
| 4B llama.cpp | 1022.4 | 1161.2 | 1162.0 | 1392.1 |
| 8B parent | 380.6 | 540.0 | 612.3 | 726.9 |
| 8B final | 459.3 | 459.5 | 509.1 | 630.1 |
| 8B llama.cpp | 1862.7 | 2116.9 | 2117.8 | 2519.2 |

Earlier arrivals waited longer in both GoAI comparisons.
The peer reported 128 cached rows on 121 requests per model
and zero on seven first-burst requests. GoAI also shared
rows within each burst. The final build matched 253 of 256
peer texts. The comparison includes scheduling and reuse.

### Held-out contexts and numerical checks

Use the [held-out families](#confirm-on-held-out-families-and-unrelated-requests)
with H=320 and 512 tokens per slot. Run the initial change,
parent and final build separately. Each cell below covers
14 bursts. Repeat the 4B controls at H=64 with one, four
and eight groups for 16 bursts each. The table gives median
ms to first text for every client and to final text.

| Model or control | Parent | Final |
| --- | ---: | ---: |
| Phi-4 Mini | 372.4 / 549.1 | 304.0 / 478.2 |
| Granite-4.2-3B | 388.4 / 561.0 | 287.8 / 458.4 |
| Qwen2.5-Coder-7B | 707.5 / 975.7 | 507.3 / 790.9 |
| 4B one group | 198.8 / 273.7 | 173.4 / 247.6 |
| 4B four groups | 669.1 / 742.2 | 540.6 / 616.2 |
| 4B eight independent inputs | 1072.5 / 1147.9 | 1084.4 / 1166.8 |

The independent control had no additional prefix to share.
Time to reach everyone rose 1.1%. With four pairs the
earliest client waited 540 ms versus 217 ms on the parent.
Measure both when choosing a collection policy.

The final build matched 973 of 976 texts from the first
parent launches. The three differences also occurred with
the initial scheduler change. CPU greedy replay matched the
first parent in all three. Continuing from the second-ranked
token at the indicated decision reproduced the revised text.
On 8B the second parent launch also produced the revised text.
Use the same per-slot context as the server, including
512 tokens on Phi.

| Model | Pass | Shortest suffix | Client | Output position | CPU first / second ID | Gap |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 8B | 0 | 120 | 3 | 1 | 3094 / 39132 | 0.005344 |
| Phi | 1 | 85 | 6 | 5 | 272 / 11 | 0.005601 |
| Granite | 1 | 110 | 2 | 5 | 279 / 856 | 0.002182 |

Pass and client indices start at zero. Output positions
start at one. These near ties show why first-token score
checks alone cannot establish full response equivalence.

## Short Qwen3-8B first-page forks

At `a96b422c5`, the [17-row copy limit](#bound-the-qwen3-8b-first-page-copy)
also served as the minimum shared length. A 16-token
opening shared by 16 branches could therefore require
256 projections of input rows instead of a single shared
pass followed by private suffixes.

On a 19-core M2 Pro with Go 1.27.5, keep the same mapped
Qwen3-8B-Q4_K_M weights, paged F16 KV and the five existing
sensitive bursts. First lower only the minimum to eight.
The 120 general checks passed but client 4 of the 16-client
burst with 16 shared rows changed its greedy choice.
The total variation distance was only 0.000566.

For burst 32 in `TestQwen3FirstPageDecisions`, retain the
independent reference vectors and use a fresh pool for each
copy width from 8 to 16. Only copying 13 rows kept all 16
top tokens. Use this as a candidate for held-out testing.
Copy all 8–13 common rows, 13 of 14–16 and the existing 17
of 17–31. Exact matches and complete pages keep the original
policy. The shorter split trades some recomputation for a
different projection width. It does not guarantee identical
rounding for every prompt.

### First-page serving sweep

Use the [short prompt setup](#automatic-short-prompt-sweep)
with streaming completions, caching, temperature zero,
repeat penalty one and EOS ignored. Prime each server with
ID 13. Visit common lengths L from 7 through 17 then 24,
twice. For zero-based pass r, length index j and client i,
let b equal `20*r+j`. Start with ID `1000+100*b` and take
the first L−1 IDs from the
[cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix).
Append ID `20000+100*b+i`, the first `2+i%4` IDs below and
ID 13.

```text
4291 87 3122 16 18 24712 2075 37825 33902 36879 2805 72 32814 3359 58659
```

With calibration and speculation off, 16 slots, 8,192
unified KV tokens, 256 tokens per slot and four outputs,
run the candidate and then the parent. Pool 18 changed
bursts per client count. Measure milliseconds from earliest
send. Take the median across bursts of the earliest client,
the mean client time, the last client to see text and the
last client to finish.

| Clients | Earliest parent → revised | Mean | All clients | Finish |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 137.6 → 156.8 | 241.7 → 164.6 | 292.5 → 166.4 | 403.8 → 286.8 |
| 8 | 77.3 → 81.6 | 430.9 → 210.3 | 560.6 → 246.3 | 687.5 → 364.6 |
| 16 | 82.1 → 80.8 | 756.6 → 350.6 | 1078.4 → 457.1 | 1203.4 → 598.8 |

All 672 paired responses matched including controls.
Earlier arrivals can wait longer when the shared pass runs.

### Automatic and held-out comparisons

Use the same lengths with eight clients, eight output tokens
and fresh calibration homes in revision, parent, parent,
revision order. All plans selected 16 slots and 40,960
tokens per request. Compare against llama-server build
10566 with 16 slots, 8,192 unified KV tokens, flash attention
and full GPU offload. Report milliseconds as above over 36
changed bursts per GoAI build and 18 for the peer.

| Server | Earliest | Mean | All clients | Finish |
| --- | ---: | ---: | ---: | ---: |
| GoAI parent | 81.8 | 422.9 | 557.1 | 850.6 |
| GoAI revised | 81.8 | 217.4 | 251.6 | 535.4 |
| llama.cpp | 513.1 | 513.7 | 514.5 | 1425.8 |

The revised server reported seven followers per changed
burst. The parent and peer reported no shared rows there.
The controls at 7, 17 and 24 shared IDs went from 344.2 to
363.9 ms to reach every client. All 384 paired GoAI texts
matched including controls. Of 192 peer texts, 187 matched
the first revised launch.

For a separate sweep, use the fixed configuration with
eight outputs. Visit L=8 through 16 twice with the same b
formula. Start with `9000+b` and take L−1 IDs from the
15-ID array above. Append `23000+100*b+i`, then `1+i%7`
IDs starting at position 17 of the cycled sequence, then
ID 13. Run the parent before the revision at four and 16
clients. Reverse the order at eight clients and increase
the private continuation to `32+i%7` IDs before ID 13.

| Clients and continuation | Earliest parent → revised | Mean | All clients | Finish |
| --- | ---: | ---: | ---: | ---: |
| 4 short | 197.2 → 81.2 | 234.3 → 149.0 | 262.2 → 160.5 | 541.6 → 445.4 |
| 16 short | 83.8 → 82.4 | 773.1 → 363.6 | 1117.2 → 466.8 | 1482.4 → 858.5 |
| 8 long | 273.9 → 907.4 | 956.1 → 911.5 | 1260.5 → 925.0 | 1549.4 → 1232.1 |

Longer private continuations cost the earliest client
substantial time even as the last client finished sooner.
Across all three sweeps, 503 of 504 paired responses
matched. In the long case at L=16, pass zero, client 4,
CPU replay at the same context length ranked ID 18 ahead
of 15 by 0.0006485 logits at output three. Greedy CPU
replay reproduced the revision. Taking ID 15 and continuing
greedily reproduced the parent text.

### Check the split against independent scores

Queue all clients before scheduling. Compare each sampled
row with separate full prefill and decode. The 8B grid
covered 120 first-page cases, the 60 earlier sensitive
cases and 72 new branches with 32–39 private tokens. All
252 top choices matched with maximum total variation
0.001177. Repeat the 120 first-page cases on the other
[four dense checkpoints](#share-the-first-partial-kv-page).
All 480 choices matched, with maximum total variation
0.001906.

```sh
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseFirstPageFork$' -count=1 -v
GOAI_TEST_QWEN3_Q4_K="$QWEN8B" go test ./nlp/gpu -run '^TestQwen3(FirstPageDecisions|ShortHeaderForks)$' -count=1 -v
go test -race ./nlp/gpu -run '^TestShortFirstPageForkLimit|^TestFirstPagePromptFork|^TestConcurrentPromptTailPolicy' -count=10
```

## Qwen3 mixed prefill alignment

At `096efc4fa`, the [longer private continuations](#automatic-and-held-out-comparisons)
could reach the earliest client much later than an unrelated
prompt. A prequeued burst and a prompt arriving while another
client decodes exercise different code. Measure them separately.

### Check the first-client tradeoff

Use Qwen3-8B-Q4_K_M on a 19-core M2 Pro with Go 1.27.5.
For the prequeued experiment, use the long private continuation
formula above with eight slots, 512 tokens per slot and eight
greedy outputs. Queue every client before starting the scheduler.
Vary the common length through 8, 8, 10, 12, 13, 16, 9, 11,
14 and 15 with b equal to the zero-based trial number. Discard
the first trial. Measure all clients from one start time and
record each gap between successive outputs. Report median ms
across the remaining nine bursts.

| Trial | Earliest | Mean | All clients | Finish | Worst gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 921.7 | 921.7 | 921.7 | 1222.1 | 43.8 |
| Limit first private pass to 128 | 518.3 | 847.5 | 1049.7 | 1342.6 | 120.8 |
| Also align mixed rows | 493.8 | 803.2 | 1004.0 | 1290.5 | 100.0 |
| Score the first complete prompts within 128 rows | 367.9 | 790.4 | 1068.9 | 1359.9 | 100.2 |

The staged passes moved work into the streaming interval.
They delayed group completion and increased the longest gap.
Keep the existing prompt-only schedule. For a live mixed
pass, 32 prompt rows plus one to four decode rows can require
a fifth eight-row projection tile. Use the existing dense
alignment rule on the mapped Qwen3 paged F16 path at the
32-row limit. Charge decoding rows against that limit,
retain at least 28 prompt rows and keep the original limit
if the longest prompt would otherwise need one more step
to finish from this pass.

### Interrupt active streams

Use the [Qwen3 models](#short-qwen3-prompt-groups), streaming
completions, temperature zero, repetition penalty one, prompt
reuse disabled and EOS ignored. Prime with 32 inputs and
four outputs. Start k clients together, each with eight
input IDs and 24 outputs. Once all have received nonempty
text, send one more prompt requesting four outputs. Include
only gaps between nonempty text events on the original
streams that overlap the wait for the incoming first text.

Use prompt ID `1000 + 100*r + i`, the first L−2 IDs of the
[cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
continued to 187 and repeated as needed, and ID 13. Use
r=0 for warmup, then increment r per interruption. Client i
starts at zero and the incoming client uses i=k.

First disable calibration and speculation. Use 16 slots,
16,384 unified KV tokens and 2,048 tokens per request.
For k=1, 2 and 4 visit lengths 257, 513, 288 and 480. Run
parent then revision on 8B and reverse the order on 4B.
At four active streams the 4B incoming first-text median
rose from 940 to 960 ms, while completion fell from 1,158
to 1,131 ms. All 80 paired texts matched.

Repeat with fresh automatic plans on GoAI and lengths 257,
481 and 513 for k=1, 2, 3 and 4. Run parent, revision,
revision, parent on 8B and reverse the order on 4B. Both
models selected 16 slots and 32 mixed prompt rows. Compare
with llama-server build 10566 using 16 slots, 32,768 unified
KV tokens, full GPU offload and flash attention.

Report medians over 24 GoAI interruptions per build and
model and 12 per peer. Start the clock when sending the
new request. First measures its first text. Finish measures
the latest final text of any stream. Take the longest and
the mean gap per interruption before computing medians.
All times are in milliseconds.

| Model and build | First | Finish | Worst gap | Mean gap |
| --- | ---: | ---: | ---: | ---: |
| 4B parent | 1158.8 | 1306.5 | 76.7 | 65.7 |
| 4B revised | 1142.7 | 1250.8 | 73.9 | 59.6 |
| 4B llama.cpp | 890.1 | 1505.4 | 853.6 | 407.9 |
| 8B parent | 1980.7 | 2230.9 | 129.8 | 112.5 |
| 8B revised | 1804.2 | 1986.6 | 112.8 | 95.2 |
| 8B llama.cpp | 1630.2 | 2629.4 | 1571.4 | 742.9 |

The peer delivered new text sooner but paused existing
streams longer. At four active clients on 4B, the incoming
median rose from 1162.4 to 1185.1 ms. The revision reduced
group completion time at each tested client count. All
168 automatic response pairs matched. The first revised
launch matched 78 of 84 peer responses.

### Confirm mixed scores and the original burst

For each active count, feed a fixed token to each decode
stream while prefilling 256 new rows. Compare every active
score vector to separate decode and both follow-up rows of
the new request to standalone prefill and decode. All 196
greedy choices agreed across 4B and 8B. Maximum total
variation was 0.001738.

```sh
CGO_ENABLED=0 go test ./nlp/gpu -run '^TestQwen3MixedPromptRows$'
GOAI_TEST_QWEN3_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestQwen3MixedPromptScores$' -count=1 -v
```

Replay the original eight-client, long-continuation HTTP
sweep with the revision first, then the parent. Median
earliest text fell from 167.5 to 156.4 ms, mean client
time from 901.5 to 875.5 ms, last first text from 1130.5
to 1044.9 ms and completion from 1420.7 to 1332.4 ms.
Arrival timing determines whether a mixed step occurs.
A fully queued prompt-only pass retains the earlier delay.

Of 144 responses, 143 matched. At L=16 on pass zero for
client 4 the same two texts appeared as in the
[earlier comparison](#automatic-and-held-out-comparisons),
this time with the parent matching CPU replay. The revised
answer followed the second-ranked token at output three,
0.0006485 logits below the first.

## Wide projection tails

On M2 Pro, mapped Q4_K and Q6_K products with at least
2048 inputs and 1024 outputs use a single compact slice at
33, 34 and 49 rows. Pack the trailing rows first. Each lane
can then walk the full tiles contiguously and reuse the
unpacked weights for one or two dot products. Keep matrix
accumulation for remainders of larger products. For fresh
Qwen3 prompts with the 4B or 8B mapped tile policy and F16
paged KV, include row 33 in the prompt pass to save a decode.

Compare against `9c2341433` with the same benchmark widths.
Stream twenty resident 2048 by 6144 matrices per iteration
in one command buffer. Warm the pipeline for each width.
In two paired runs, 33-row throughput rose 12–16% across
both formats. At 50 rows Q6_K gained only 2–3% in the
experiment, so keep that width on the padded path.

```sh
go test ./backend/metal -run '^$' -bench '^BenchmarkMappedProjectionTails$/^Q[46]_K$/^(32|33|34|35|48|49|50|51)$' -benchtime=10x
go test ./backend/metal -run 'TestQwenProjectionTails|TestMappedPrefillSharedPack' -count=1
GOAI_TEST_QWEN3_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestQwen3ProjectionTailScores$' -count=1 -v
```

For HTTP, use Go 1.27.5, Qwen3-4B-Instruct-2507 and Qwen3-8B
Q4_K_M, one slot, 8192 unified KV tokens, calibration off
and no speculation. Stream four greedy tokens with a repeat
penalty of one. Measure from request start to first nonempty
text. Run parent, revision, revision, parent in fresh servers.
In each process prime with token 13, then sweep lengths 32,
33, 34, 35, 48, 49 and 50 five times. Discard sweep zero for
timings. For length L and sweep r start with 1000 + 1000r + L,
take L minus two IDs from this list and end with 13.

```text
32 14689 6522 3790 28051 6265 11 30801 11 321 12266 30459
13 39132 82 3150 33606 11 9403 854 11 5640 5821 11 321
279 1324 314 6522 20406 13 2302 9150 1330 10964 321 1830
836 22980 1754 1936 13 24323 287 2426 264 2880 314
```

Median first text in milliseconds. The last two columns
are a separate five-sweep run at the three changed widths,
revision first, then llama-server build 10566 with
`-np 1 -c 8192 --kv-unified -ngl 999 -fa on`.

| Model | Tokens | Parent | Revision | Revision repeat | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 33 | 77.6 | 64.0 | 64.3 | 124.3 |
| 4B | 34 | 72.7 | 66.4 | 66.8 | 124.2 |
| 4B | 49 | 95.6 | 86.2 | 86.1 | 126.9 |
| 8B | 33 | 126.9 | 107.3 | 107.4 | 223.4 |
| 8B | 34 | 123.1 | 111.9 | 112.8 | 223.1 |
| 8B | 49 | 163.8 | 147.5 | 148.1 | 227.1 |

Control medians moved at most 0.5 ms. All requests in the
sweeps reported zero cached tokens. Generated text matched
for all 70 distinct parent comparisons and all 30 llama.cpp
comparisons. These are warm single-client measurements.

Test every full tile against an independent eight-row call
and every new dot against the existing nine-row GPU path.
Both matched exactly. Keep the float64 relative L2 check
on the shared-pack fixture. On repeated synthetic weight
rows, cancellation produced relative L2 up to 5.03e-6.
Also measure each absolute dot error divided by the sum of
absolute products. The largest was 5.30e-8 rounded up.
Across both models all 28 fresh and replayed greedy choices
agreed with separate decode. Maximum total variation was
0.000377.

## Compact tails on even tile counts

At 25, 26, 41, 42 and 57 rows, the padded row count spans
four, six or eight tiles. Mapped Q4_K and Q6_K layers on
M2 Pro normally use 16-row slices below 4096 outputs.
First try trailing dots only above that crossover. Then
use one compact slice down to 1024 outputs on layers with
at least 2048 inputs. This lets the narrow layers reuse
each weight across the full prompt too. Keep 58 rows on
the original path. The wide-only experiment saved less
than 1 ms there on 4B.

In the 4B three-way screen at 41 rows, median first text
took 87.8 ms on the parent, 82.7 ms with wide outputs only
and 75.1 ms with both. This single run used fixed settings
and three timed sweeps. The 6144-output microbenchmark
alone cannot reveal the benefit on narrow layers.

Carry the original row count into dispatch. For example,
129 rows at 1031 outputs split into five slices, the first
with 25 rows at offset zero. Checking the offset alone
would silently change that slice's reduction order.
Keep full matrix rows bitwise equal to eight-row products
and check each new dot against a separate nine-row call
and float64 accumulation. Exercise both sides of the
crossover, ragged output groups and repeated pipelines.

Use the [wide projection protocol](#wide-projection-tails)
against `88e43bd96`, extending the token list with
`279 8059 1433 748 5395 628 1716 9403 12348`. Sweep
24–27, 40–43 and 56–58 inclusive. Start each process with
a fresh home directory and `--calibrate auto`. Omit the
slot, context, KV and speculation overrides. All processes
selected 16 slots and F16 KV with 256 prompt rows on 4B
or 512 on 8B. Available KV capacity varied. Send one
request at a time after startup. Medians in milliseconds
cover eight timed requests per build and length.

| Tokens | 4B parent | 4B compact | 8B parent | 8B compact |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 61.2 | 51.9 | 100.8 | 88.0 |
| 26 | 61.6 | 56.3 | 100.9 | 92.8 |
| 41 | 88.7 | 75.7 | 143.3 | 128.1 |
| 42 | 88.7 | 78.7 | 143.5 | 133.7 |
| 57 | 110.7 | 97.5 | 182.5 | 166.8 |

Control medians moved at most 0.9 ms. Across all 440
requests including warmup, every prompt had zero cached
tokens and all 110 distinct comparisons matched generated
text on both passes. The two models agreed with separate
decode on all 68 fresh and replayed greedy decisions.
Maximum total variation was 0.000377.

For a fixed-capacity comparison, restore the one-slot
settings above and run the revision followed by llama.cpp
build 10566 at the five changed lengths. All 50 responses
matched. First text took 53.3–99.2 ms on 4B and 85.1–167.2
ms on 8B. The corresponding llama.cpp ranges were 79.3–127.3
and 125.7–229.5 ms. Paired speedups ranged from 1.28× to
1.76×. This comparison covers warm requests only.

Repeat the parent comparison at 25–27, 41–43 and 57–58
tokens with Phi-4-mini-instruct, Granite-4.2-3B and
Qwen2.5-Coder-7B-Instruct Q4_K_M. These models can leave the
last token for decode, moving the observed crossover by one.
All 96 responses matched over four sweeps. On Coder the
first comparison showed slower controls, including 137.6
to 152.1 ms at 41 tokens. Repeat in revision, parent,
parent, revision order with six sweeps per process and
discard the first sweep for timing. The 25, 41 and 57 token
controls moved at most 1.1 ms. At 42 tokens the median fell
from 167.0 to 140.0 ms. All 48 distinct responses matched.

## Nested groups behind a cold header

The [cached header experiment](#nested-groups-behind-a-cached-header)
started every client at the same restored position. At
`00eac12aa`, a new 64-token header kept the groups connected
after the first client computed it. The scheduler could
repeat the partial page at the end of each shorter prompt.

Once a request holds the common full pages and none has
advanced beyond them, split the sorted group at the minimum
adjacent match. Check every chain before changing the plan.
If all qualify, copy the header to each longest prompt that
still needs it. The shorter prompts can then reuse their
complete prefix. A blocked leader, unrelated singleton or
incomplete chain keeps the ordinary planner.

Prequeue eight clients in two groups. Each group has four
nested prefixes of lengths L through L+3 after the header.
Exclude the final sampling token. The minimum work is
`64 + 2*(L+3)` rows per burst. With Qwen3-4B on a 19-core
M2 Pro, the parent computed 332, 332 and 460 rows for L of
56, 80 and 120. The new planner computed 182, 230 and 310.

```sh
go test -race ./nlp/gpu -run '^TestNestedPrompt' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNested(Cold|Cached)Header$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedColdHeader$' -benchtime=4x
```

With headers both cold and primed, check each client's
cached count and compare the next-token distribution with
independent inference. Use Qwen3-4B and 8B, Phi-4-mini,
Granite-4.2-3B and Qwen2.5-Coder-7B Q4_K_M. All 400
greedy decisions agreed. Maximum total variation was
0.001116.

For HTTP follow the [interleaved prompt protocol](#separate-planning-from-collection)
with Go 1.27.5. Prime with ID 13 alone. Prepend the first
64 IDs of the same sequence to each request, replacing
the first ID with `5000 + 20*r + j` for a new header
per burst. Time from the earliest send. Visit each length
twice per process, parent then revision and revision then
parent. Run llama-server build 10566 with 16 slots, 8192
unified KV tokens, all layers on GPU and flash attention.

Median milliseconds across 32 bursts per GoAI build and
16 llama.cpp bursts follow. The first two columns of
timings measure the first and last client to receive text.
The final column measures completion of the whole burst.

| Model | Server | Earliest | Last first text | Completion |
| --- | --- | ---: | ---: | ---: |
| 4B | Parent | 514.3 | 625.0 | 699.7 |
| 4B | Revision | 333.7 | 435.8 | 509.5 |
| 4B | llama.cpp | 1826.7 | 1828.0 | 2057.6 |
| 8B | Parent | 995.0 | 1014.6 | 1141.9 |
| 8B | Revision | 568.7 | 690.4 | 822.8 |
| 8B | llama.cpp | 3370.0 | 3371.1 | 3765.6 |

The llama.cpp server reported no cached tokens. This test
measures sharing within a burst and says little about
unrelated requests. The mean number of prompt rows after
subtracting reported hits and sampling tokens fell from
310.7 to 228.3 on 4B and 322.3 to 228.6 on 8B.

Repeat with automatic calibration, revision first, 16 bursts
per build and model. All four processes selected 16 slots
and F16 KV. Time until all clients saw text fell from 625.5
to 490.9 ms on 4B and 978.0 to 739.7 ms on 8B. Completion
fell from 699.7 to 562.5 ms and 1104.4 to 870.4 ms.

All 256 distinct client responses matched the parent in
both fixed orders and with automatic calibration. Five
differed from llama.cpp in both GoAI builds.
Replay the differing prompts one token at a time with
GoAI's CPU Qwen3 decoder, choosing the largest logit for
each of four output tokens. Decoded text matched GoAI
Metal on all five. To reproduce, use the following
zero-based pass, length and client indices.

| Model | Pass | L | Client |
| --- | ---: | ---: | ---: |
| 4B | 0 | 56 | 3 |
| 4B | 1 | 60 | 7 |
| 8B | 0 | 88 | 4 |
| 8B | 1 | 112 | 5 |
| 8B | 1 | 112 | 6 |

## Nested prompts with partial header pages

At `c8c68f16d`, the [cold header planner](#nested-groups-behind-a-cold-header)
required an exact page boundary. An otherwise identical
prompt tree could repeat work just because the common
header ended 12 rows into a page. Use the existing private
tail copy for each chain leader. When no page is available,
the decoder reports how far the copy actually got. The
leader computes the remaining rows from that position.

On M2 Pro with Go 1.27.5, prequeue eight Qwen3-4B clients
in two interleaved chains. Increase the header from 64 to
76 tokens and shorten each suffix by 12. Keep the final
sampling row separate. Across five benchmark iterations,
the leader work reached the minimum of one header plus
the two longest suffixes.

| Shortest prefix | Parent rows | Revised rows | Parent ms | Revised ms |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 320 | 170 | 631.8 | 328.1 |
| 144 | 320 | 218 | 614.4 | 422.6 |
| 184 | 448 | 298 | 882.2 | 546.2 |

```sh
go test -race ./nlp/gpu -run '^TestNestedPrompt' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNestedPartialHeader$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedPartialHeader$' -benchtime=5x
```

All 200 cache counts and greedy decisions agreed with the
expected reuse and independent inference across Qwen3-4B,
Qwen3-8B, Phi-4-mini, Granite-4.2-3B and Qwen2.5-Coder-7B
Q4_K_M. Maximum total variation was 0.001536. Separately,
with no spare pages, a 48-row header credited 32 rows to
each leader and left 59 of 91 rows for each to compute.

Repeat the cold header HTTP protocol with 76 header tokens
and suffix lengths 32, 40, 44, 48, 60, 64, 76, 80, 96 and
112 in one pass per process. Use parent, revision, revision,
parent order. The median time until every client saw text
fell from 572.3 to 462.8 ms on 4B and from 882.5 to 694.0 ms
on 8B. Burst completion fell from 646.1 to 536.6 ms and
1008.7 to 818.6 ms respectively.

Of 320 paired texts, 319 matched. On 8B at suffix length
64, client 6 produced a different first token in the first
revised run. Replaying on CPU favored the parent's token
5640 by 0.000456 logits over 48510. Forcing 48510 and then
continuing greedily reproduced the other text exactly.
The reverse-order pair agreed.

For automatic calibration use the same suffix sweep with
header lengths 40, 47, 63, 72, 76, 80, 87, 95, 111 and 124
respectively. Run revision, parent, parent, revision with
a fresh calibration directory per process. All selected
16 slots and F16 KV. All 320 paired texts matched.

Across the two orders, median time until every client saw
text fell from 549.6 to 482.2 ms on 4B and from 882.1 to
807.8 ms on 8B. The earliest client improved from 475.4
to 331.9 ms and 757.6 to 562.0 ms respectively. The first
8B revision process selected a 256-row prompt limit while
the parent selected 512. In reverse order both selected
512, and last first text fell from 904.1 to 844.3 ms.
These results cover related requests in a burst. Unrelated
requests still use the ordinary scheduler.

## Short nested suffixes

At `28b8f9dc4`, the scheduler could copy a partial
[shared header](#nested-prompts-with-partial-header-pages)
but required another 32 tokens before planning nested
prompts within each group. This repeated most of the work
for short extensions. Allow sharing once a group has eight
common rows beyond the header. Keep the existing minimum
of eight rows in the last partial page, the first-page
policy and the limit on the gap between prompt lengths.

On a 19-core M2 Pro with Go 1.27.5, prequeue eight clients
in two interleaved chains after a fresh 64-token header.
Use shortest suffix length L with extensions of zero to
three tokens in each chain. The minimum prefill work is
`64 + 2*(L+3)` rows before sampling. Run the new benchmark
with both versions of `batch_prefix.go` in parent, revision,
revision, parent order. Times are the means of two runs
of five iterations each on Qwen3-4B-Instruct-2507 Q4_K_M.

| L | Parent rows | Revised rows | Parent ms | Revised ms |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 140 | 86 | 274.3 | 187.9 |
| 16 | 204 | 102 | 399.4 | 203.6 |
| 31 | 196 | 132 | 373.1 | 259.4 |

```sh
go test -race ./nlp/gpu -run '^TestNestedPrompt' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestDenseNested(Cold|Partial)Header$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkDenseNestedColdHeader$/^(eight|sixteen|tail)$' -benchtime=5x
```

For HTTP, follow the [cold header protocol](#nested-groups-behind-a-cold-header)
with L of 8, 9, 12, 15, 16, 17, 20, 23, 24, 27, 28 and
31, one sweep per process. Use 16 slots and 8192 unified
KV tokens, parent first and last. Across 24 bursts per
build and model, median time until every client saw text
fell from 406.1 to 217.8 ms on 4B and from 650.0 to
378.0 ms on 8B. Completion fell from 479.0 to 290.8 ms
and 781.7 to 511.7 ms respectively. All 384 paired
four-token texts matched.

Across the aligned and partial cold-header model tests,
all 760 cache counts and greedy decisions agreed with
expected reuse and independent inference on Qwen3 4B and
8B, Phi-4-mini, Granite-4.2-3B and Qwen2.5-Coder-7B Q4_K_M.
Maximum total variation was 0.001555. The scheduler test
covers the seven- and eight-row boundary separately.

Repeat with automatic calibration, revision first. Use
64 header tokens for the first sweep and 76 for the
second, keeping the suffix lengths fixed. All processes
selected 16 slots and F16 KV, with 256 prompt rows on 4B
and 512 on 8B. All 384 paired texts matched. The medians
below measure milliseconds until every client saw text.

| Header | 4B parent | 4B revised | 8B parent | 8B revised |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 408.2 | 217.0 | 655.4 | 357.8 |
| 76 | 315.1 | 266.5 | 515.4 | 448.0 |

The second sweep includes lengths where the last partial
page has fewer than eight rows and the planner stays on
the ordinary path. These results apply to nested requests
sharing a new header. A lone request follows its usual path.

### Check the independent client

In a separate experiment, allow the last client to share
only the 64-token header while the other seven form two
chains. Use the fixed settings and lengths from
[partial header pages](#nested-prompts-with-partial-header-pages).
Running that client beside both leaders reduced median
last first text from 542.1 to 516.4 ms on 4B, but delayed
its own first text from 371.7 to 508.9 ms. On 8B its wait
rose from 628.2 to 797.4 ms. One chain of seven requests
with an independent eighth client also increased the
independent client's median wait on both models. Reject
both changes and retain the independent-client fallback.

## Scoring short mapped dense prompts

At `621794fb3`, a single Phi-4 Mini, Granite-4.2-3B or
Qwen2.5-Coder-7B request could finish prefill and then
read the model again to score one last row. Use the existing
joint scoring path for 3–64 uncached rows of a complete
text prompt or a suffix after a cache hit. Identify the
measured M2 Pro Q4_K_M layouts from the mapped Q6_K down
projection. The gate and up projections are packed together
on Phi. Require paged F16 KV and keep separate drafts,
control vectors, media, chunk remainders and concurrent
requests on their previous paths.

First sweep 45 fresh prompt lengths from 2 through 128.
The exploratory build changed one Granite response at
length two on pass one. At 65, adding the last row cost
more than a separate decode on all three models. Within
the second tile the savings were smaller and depended on
alignment. Keep the two-token case and widths above 64
on the existing schedule.

For every eligible width, compare logits with a separate
last-token decode on a fresh sequence and after a 64-token
prefix. Also restore the completed prompt and require a
hit through the penultimate token before decoding again.
All 744 greedy decisions matched. Maximum total variation
was 0.001978.

```sh
go test ./backend/metal -run '^TestMappedDensePromptSampleRows$' -count=1
go test -race ./nlp/gpu -run '^TestMappedDensePromptSampling$' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestMappedDensePromptScores$' -count=1 -v
```

Use Go 1.27.5 on a 19-core M2 Pro with the
[short prompt protocol](#isolate-scoring-and-projection).
Visit lengths 2, 3, 4, 8, 9, 12, 16, 17, 24, 25, 32, 33,
40, 48, 57, 64 and 65 for four sweeps. Repeat with a
128-token prefix from the same sequence, primed with
ID 13 appended. Run parent, revision, revision, parent
and discard sweep zero per process and prefix for timings.

Median milliseconds to first nonempty text across the 15
eligible widths follow. Each width contributes six timed
requests. The 2- and 65-token controls retain separate
scoring. Every request reported the expected cached
length. All 816 paired four-token texts matched including
warmup and controls.

| Model | Cached tokens | Parent | Joint scoring | Parent at 3–8 | Joint at 3–8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phi-4 Mini | 0 | 57.7 | 44.4 | 39.1 | 24.4 |
| Phi-4 Mini | 128 | 60.2 | 46.6 | 40.2 | 25.1 |
| Granite-4.2-3B | 0 | 57.8 | 43.0 | 38.7 | 23.1 |
| Granite-4.2-3B | 128 | 60.4 | 45.4 | 39.6 | 23.9 |
| Qwen2.5-Coder-7B | 0 | 98.3 | 75.1 | 63.7 | 40.3 |
| Qwen2.5-Coder-7B | 128 | 100.1 | 77.2 | 66.0 | 40.5 |

### Held-out short text requests

For each checkpoint encode the lines below individually
with its GGUF tokenizer. Pass the same token IDs to each
server without a chat template. These inputs span 5–17
tokens and have distinct first IDs within each model.
Run revision, parent and llama-server build 10566 in that
order. Use fresh automatic calibration for GoAI and
`-np 1 -c 8192 --kv-unified -ngl 999 -fa on` for llama.cpp.
Send one request at a time after the one-token prime.
Keep the four-token sampling settings above. All requests
reported zero cached tokens.

All GoAI launches selected 16 slots and F16 KV. On Phi
the parent selected a 256-row prompt limit and the revision
selected 512. The other models selected 512 in both runs.
These prompts fit both limits. Medians in milliseconds
measure warm first text over one sweep of 24 prompts.
The servers have different slot and capacity settings.

| Model | Parent | Revision | llama.cpp |
| --- | ---: | ---: | ---: |
| Phi-4 Mini | 39.12 | 24.34 | 67.80 |
| Granite-4.2-3B | 38.74 | 24.71 | 62.08 |
| Qwen2.5-Coder-7B | 63.88 | 44.04 | 118.29 |

All 72 generated texts matched the parent and 69 matched
llama.cpp. Both GoAI builds differed from llama.cpp on
Granite prompts 1, 7 and 16. Greedy CPU replay with
`QuantGraniteFromGGUF` matched GoAI Metal on all three.
The source of the cross-engine difference remains open.

```text
Write a Go function that returns the larger of two integers.
What does a mutex protect?
How many hours are there in two days?
Translate good morning into French.
Name three programming languages.
List the steps for making tea.
Implement a binary search over a sorted slice of strings.
Explain why a buffered channel might block.
Find the missing number in 2, 4, 6, 8,
Calculate the sum of the first ten positive integers.
Describe a rainy day in one sentence.
Give an example of a SQL join.
Complete this Python function: def square(x):
Suggest a name for a small coffee shop.
Define a linked list.
Why is the sky blue?
Summarize how a solar panel produces electricity.
When would you use a hash map?
Where is the Eiffel Tower?
Which planet is closest to the Sun?
Convert 100 degrees Celsius to Fahrenheit.
Create a three-item packing list for hiking.
Return only the JSON object for a user named Sam with id 42.
Is zero an even number?
```

## Scoring queued dense prompts

At `866ae7469`, the [short dense prompt path](#scoring-short-mapped-dense-prompts)
saved a decode for one request. Two or more queued prompts
still reserved the final token of each for another pass.
On the same M2 Pro layouts, score two to four eligible
prompts together when every remaining prompt has 3–12
tokens, including suffixes after a cache hit.
Keep the existing admission and collection rules. Shared
prefix stops, blocked outputs and incomplete batches
retain their original paths.

### Separate collection from scoring

On Phi-4 Mini, try the Qwen3 collection window with eight
simultaneous clients, fresh lengths 3, 4, 6, 8, 9, 10, 12
and 16, two sweeps and four output tokens. With collection
and joint scoring, median time until everyone saw text
fell from 164.5 to 111.5 ms. The earliest client's median
wait rose from 35.0 to 101.9 ms. Reject the extra wait.

Instead queue all clients before starting the scheduler.
Generate one token per client and check row accounting.
Compare two, four, eight and sixteen clients. At 16 clients
with nine tokens each, including the final rows increased
latency by 13–15% across the three models. Limit the
optimization to smaller groups and verify three clients
independently.

Use Go 1.27.5 on the 19-core M2 Pro. Run the same benchmark
with the parent and revised `batch_scheduler_step.go` in
parent, revision, revision, parent order. Average the two
five-iteration timings for each prompt length, then take
the median across lengths 3, 4, 6, 8, 9, 10 and 12. These
are milliseconds to finish a fully queued batch. Arrival
timing can reduce or eliminate the saving over HTTP.

| Model | Clients | Parent ms | Joint ms |
| --- | ---: | ---: | ---: |
| Phi-4 Mini | 2 | 53.68 | 33.75 |
| Phi-4 Mini | 3 | 61.92 | 42.99 |
| Phi-4 Mini | 4 | 73.75 | 54.93 |
| Granite-4.2-3B | 2 | 54.65 | 33.66 |
| Granite-4.2-3B | 3 | 62.65 | 42.45 |
| Granite-4.2-3B | 4 | 74.66 | 54.21 |
| Qwen2.5-Coder-7B | 2 | 89.12 | 54.76 |
| Qwen2.5-Coder-7B | 3 | 106.57 | 74.07 |
| Qwen2.5-Coder-7B | 4 | 128.13 | 96.20 |

```sh
go test -race ./nlp/gpu -run '^TestMappedDensePromptPeersPlan$' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestMappedDensePromptPeers$' -count=1 -v
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^$' -bench '^BenchmarkMappedDensePromptPeers$/^clients=[234]$' -benchtime=5x
```

### Preserve batch geometry in the reference

Compare each first draw to the previous scheduler's
grouped prefill followed by grouped decode. Independently
check each exact replay against a standalone prefill and
decode. Test every length from 3 to 12 with two, three
and four clients, plus a mixed 3, 5, 8, 12 batch. Repeat
with a shared 128-token prefix. All 1128 greedy choices
agreed with their corresponding references. Maximum total
variation was 0.002713.

The distinction matters on Phi. With prefix IDs 100
through 227 and three extensions of three tokens starting
at 11000, 11014 and 11028, the first client received token
459 ahead of 334 by 0.004223 logits on both grouped paths.
The two standalone paths picked 334 instead, by 0.002937
with separate decode and 0.001225 with joint scoring.
The difference across batch sizes predates the change.

### Time arrivals during a prefill

Use the [short dense settings](#scoring-short-mapped-dense-prompts)
with 16 slots and 8192 unified KV tokens, 256 per slot.
Start a 64-token request for one output. After 25 ms,
while its response is pending, release four clients
together. Measure from the earliest of their sends,
including the remaining queue delay. Request one token
per client. Sweep lengths 3 through 12 in order, first
fresh and then with 128 cached tokens. Repeat in parent,
revision, revision, parent order.

For zero-based sweep index r and length index j, set
`q = 20*r + j`. Start the lead request with ID `12000 + q`
and each client i with `3000 + 100*q + i`. Fill each to
length minus one from the [cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
then append ID 13. For the cached sweep, prime the first
128 sequence IDs with ID 13 appended and prepend those
128 IDs to the four clients only.

Median milliseconds until all four clients saw text follow.
Every client reported the expected cache count and all
480 paired client responses matched.

| Model | Fresh parent | Fresh joint | Cached parent | Cached joint |
| --- | ---: | ---: | ---: | ---: |
| Phi-4 Mini | 131.7 | 118.6 | 139.5 | 126.4 |
| Granite-4.2-3B | 133.5 | 118.2 | 139.2 | 123.9 |
| Qwen2.5-Coder-7B | 268.3 | 250.2 | 271.3 | 251.4 |

Repeat once with automatic calibration, revision first,
and four output tokens per queued client. Keep one output
for the lead request. All six processes selected 16 slots
and F16 KV. The parent selected a 256-row prompt limit
on Phi and all other runs selected 512. The tested batches
fit both limits. All 240 paired client texts matched.

| Model | Fresh parent | Fresh joint | Cached parent | Cached joint |
| --- | ---: | ---: | ---: | ---: |
| Phi-4 Mini | 132.9 | 117.2 | 135.0 | 122.5 |
| Granite-4.2-3B | 132.4 | 122.5 | 139.5 | 130.0 |
| Qwen2.5-Coder-7B | 267.5 | 247.3 | 269.6 | 252.4 |

These timings depend on requests being ready together.
Simultaneous sends to an idle server may instead start
with one request followed by a mixed decode and prefill
step. The optimization adds no wait to assemble a batch.

## Scoring beside a live stream

At `2cb6863d6`, a mixed step could process the next token
of a live stream and all but the last token of a short
incoming prompt. The new request then waited for the next
decode pass. Select both output rows in the first mixed
step when the live row and the complete suffix fit one
eight-row tile on the [measured dense layouts](#scoring-short-mapped-dense-prompts).
Keep the decode row first, regardless of admission order.
Count only the preceding prompt rows as prefill. Either
client can require logits.

First try one to three live streams with one fresh prompt
of length 3 through 12. On Phi-4 Mini, median time to first
text for the new request fell from 72.5 to 51.2 ms across
the 30 cases. But the median largest overlapping pause
rose from 27.4 to 31.3 ms. One Phi response differed with
two live streams. On Qwen2.5-Coder-7B the pause rose from
42.2 to 52.8 ms. Restrict the change to one live stream
and one complete prompt with 3–7 uncached tokens.

### Fixed-capacity comparison

Use Go 1.27.5 on a 19-core M2 Pro, 16 slots, 16384 unified
KV tokens and 2048 per slot. Disable speculation and
calibration. Stream greedy completions with EOS ignored
and repetition penalty one. Prime with 32 input and four
output tokens. For each trial send an eight-token prompt
requesting ten outputs. Immediately after its first text
arrives, send the second prompt requesting four outputs.

Sweep lengths 3 through 8 twice without prompt caching,
then twice with caching and 128 prefix tokens for the new
request. Prime that prefix with ID 13 appended. Use the
[cycled sequence](#short-qwen3-suffixes-after-a-shared-prefix)
for the prefix and the interiors of both prompts. Trial
r starts at one and increments across all sweeps. Start
the active prompt with ID `1000 + 100*r` and the incoming
suffix with the next ID. End both with ID 13.

Run parent, revision, revision, parent. For each trial
measure the largest interval between active text events
overlapping the incoming wait. Report median milliseconds
over 20 trials per cell, excluding the eight-row control.

| Model | Hit | Parent first text | Revised first text | Parent gap | Revised gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phi-4 Mini | 0 | 65.04 | 41.22 | 24.09 | 23.82 |
| Phi-4 Mini | 128 | 65.98 | 41.36 | 24.39 | 24.36 |
| Granite-4.2-3B | 0 | 61.72 | 39.22 | 22.56 | 22.64 |
| Granite-4.2-3B | 128 | 62.60 | 39.64 | 22.96 | 23.12 |
| Qwen2.5-Coder-7B | 0 | 104.97 | 66.67 | 38.93 | 38.87 |
| Qwen2.5-Coder-7B | 128 | 105.43 | 68.17 | 39.06 | 39.56 |

Median time from arrival until both clients finished fell
in all six cells. All 288 paired response texts matched
including controls and both run orders.

### Automatic calibration and parity

Run revision then parent with fresh automatic calibration
and the same trial order. Both Phi processes chose 256
prompt rows, and both Granite and Coder pairs chose 512.
Granite selected 36 slots on the revision and 16 on the
parent. All other launches selected 16. Both clients fit
each configuration. Median milliseconds over ten trials
per cell follow.

| Model | Hit | Parent first text | Revised first text | Parent gap | Revised gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phi-4 Mini | 0 | 65.19 | 41.86 | 24.02 | 24.27 |
| Phi-4 Mini | 128 | 66.06 | 42.51 | 24.46 | 24.68 |
| Granite-4.2-3B | 0 | 64.97 | 41.78 | 23.97 | 23.72 |
| Granite-4.2-3B | 128 | 65.59 | 40.54 | 24.21 | 23.46 |
| Qwen2.5-Coder-7B | 0 | 105.10 | 66.48 | 39.08 | 39.01 |
| Qwen2.5-Coder-7B | 128 | 105.67 | 67.05 | 39.46 | 39.55 |

All 144 paired texts matched, including the control.
These timings cover one incoming request during one
active stream. More active streams and wider prompts
retain the previous schedule.

Compare both emitted tokens to the previous mixed step
and its following grouped decode. Feed the same next token
to the live stream, then restore the incoming prompt to
its penultimate position and score its last token again.
Include a greedy incoming client alongside a live sampler
that requires logits. All 129 distribution comparisons
agreed on the best token. Maximum total variation was
0.001393.

```sh
go test -race ./nlp/gpu -run '^TestLiveDensePromptPlan$' -count=10
GOAI_TEST_DENSE_Q4_K="$MODEL" go test ./nlp/gpu -run '^TestLiveDensePromptScores$' -count=1 -v
```

## Repeatable drift checks for screened output heads

A decoder can advance a synthetic sequence to position 505 without
evaluating the prefix. That gives the intended attention dimensions
for a 512-token midpoint. The KV values in those pages can change
between the opening and closing measurements. A screened Q6_K output
head uses the resulting activations to decide how many vocabulary
entries to score exactly. Equal row counts alone do not ensure equal
work.

On M2 Pro, use the [Mini 4B Q4_K_M release](nvidia-models.md#mini-4b-transformer-prefill)
and the same first calibration token for all twelve calls. In a separate
diagnostic build, read the greedy logits after stopping each timer.
Count scores other than negative infinity and record the winning ID.
Repeat the positioned probe after the grid. Run a second pair of probes
from position zero around the same grid. These are medians after dropping
three warmups per probe.

| Initial position | Opening candidates | Closing candidates | Opening ms | Closing ms |
| --- | ---: | ---: | ---: | ---: |
| 505 | 253650 | 776 | 17.462 | 14.187 |
| 0 | 45505 | 45505 | 14.045 | 14.144 |

The empty-history candidate counts and winners matched at every step.
The server uses that pair for drift detection when screening is active
and the budget can accommodate the extra opening probe. It still fits
the decode curve with the original context lengths. Tight budgets keep
the original grid priority. The GPU utilization check, drift thresholds,
warmups and timed sample counts are unchanged.

### Measure repeated launches

Build both binaries with Go 1.27.5. Run the revision, parent
`532b1f549`, parent and revision. Give each group its own empty home
directory and start the same server three times within it. Keep the
default calibration mode and model path. Wait for three GPU utilization
samples below 5% before each launch. Time from process launch through
HTTP readiness, then request eight greedy tokens with caching of prompt
tokens disabled. Verify completion text and stop the process before
the next launch. Record the calibration source separately. On a hit,
the duration shown for the original probe is historical.

| Group | Start 1 | Start 2 | Start 3 |
| --- | ---: | ---: | ---: |
| Revision A | 16.778 s provisional | 17.916 s fresh | 0.513 s cache |
| Parent A | 17.783 s provisional | 17.982 s provisional | 17.720 s provisional |
| Parent B | 16.927 s provisional | 16.783 s provisional | 17.398 s provisional |
| Revision B | 17.654 s fresh | 0.527 s cache | 0.514 s cache |

The six launch times totaled 104.593 s on the parent and 53.902 s
on the revision. All twelve replies matched. The benefit depends on
cache reuse. A separate parent pilot also produced a cache hit, and
real contention can still force a retry. The median for launches
that actually ran calibration was 17.559 s on the parent and 17.654 s
on the revision. This experiment measures startup only.

```sh
go test ./nlp/gpu -run 'TestScreenedCalibration|TestCalibrateRejectsDriftAndLoadedGPU' -count=3
go test ./cmd/gollama -run TestCachedProbeDuration
```

In additional startup checks on Q4_K_M models, Qwen3 4B Instruct
2507 went from provisional to fresh to a cache hit (0.277 s to
readiness). Phi-4 Mini Instruct recorded two provisional starts
before a fresh result. Its three calibration durations were 14.736,
18.283 and 18.270 s. Full process readiness also includes model
setup and exceeded 20 s for Phi. Each model returned the same
eight-token completion across its three launches.
