# M2 Pro serving concurrency sweep

The December 13, 2026 sweep used an M2 Pro with 32 GiB of unified memory
and macOS 27.0.1. Each engine served 64 jobs per workload and concurrency
cap. The open-loop generator used 32 Poisson arrivals per second, seed
1867, and a 9,216-token context limit. TTFT and end-to-end latency include
client queueing. Sampled RSS includes the server and its descendants and
can count shared pages more than once.

- GoAI revision 1d28e9911 used Go 1.27.5 and a 6 GiB KV pool.
- llama.cpp was b13171, commit 88405c1af.
- Both used Qwen3.5-9B-Q4_K_M.gguf with SHA-256
  03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8.
- vLLM-Metal was 0.35.0.dev20261213145211 with vLLM 0.35.0 and the MLX
  model mlx-community/Qwen3.5-9B-4bit at revision
  8b2b98c00a6b4d291155e4890773ca8f769aee53.

## Initial sweep

| Workload | Concurrency cap | Peak workers | Engine | Success | Requests/s | Output tok/s | Input tok | TTFT p50/p99 ms | ITL p50/p99 ms | TPOT p50/p99 ms | E2E p99 ms | Peak RSS MiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 1 | 1 | goai | 64/64 | 0.1 | 28.4 | 128.0 | 278976.1 / 565550.5 | 32.9 / 36.1 | 32.9 / 33.8 | 574054.4 | 1167.4 |
| short | 1 | 1 | llama.cpp | 64/64 | 0.1 | 27.5 | 128.0 | 292117.5 / 584919.6 | 34.0 / 41.1 | 34.0 / 44.2 | 593586.2 | 13183.7 |
| short | 1 | 1 | vllm-metal | 64/64 | 0.1 | 28.9 | 128.0 | 276041.9 / 555616.1 | 32.4 / 39.0 | 32.3 / 37.4 | 563851.1 | 13473.3 |
| short | 2 | 2 | llama.cpp | 64/64 | 0.1 | 32.7 | 128.0 | 235175.9 / 484532.8 | 57.7 / 61.4 | 57.7 / 59.5 | 499232.9 | 9907.2 |
| short | 2 | 2 | vllm-metal | 64/64 | 0.2 | 44.0 | 128.0 | 174754.4 / 359318.5 | 41.0 / 43.0 | 40.9 / 41.0 | 369740.6 | 12661.7 |
| short | 2 | 2 | goai | 64/64 | 0.1 | 34.9 | 128.0 | 220580.9 / 453396.8 | 52.6 / 174.8 | 54.0 / 54.5 | 466743.1 | 810.1 |
| short | 4 | 4 | vllm-metal | 64/64 | 0.3 | 65.5 | 128.0 | 110618.8 / 234437.1 | 52.7 / 58.4 | 52.6 / 54.5 | 247878.0 | 10960.8 |
| short | 4 | 4 | goai | 64/64 | 0.3 | 65.8 | 128.0 | 109936.8 / 232950.2 | 54.3 / 195.5 | 56.8 / 57.6 | 246789.2 | 1005.6 |
| short | 4 | 4 | llama.cpp | 64/64 | 0.2 | 55.7 | 128.0 | 129960.6 / 275451.1 | 63.9 / 88.2 | 67.6 / 68.2 | 291779.5 | 10650.9 |
| short | 8 | 8 | goai | 64/64 | 0.5 | 119.7 | 128.0 | 52880.2 / 120075.5 | 57.4 / 201.8 | 62.0 / 65.2 | 134686.1 | 1303.1 |
| short | 8 | 8 | llama.cpp | 64/64 | 0.4 | 91.9 | 128.0 | 70212.1 / 157806.0 | 71.4 / 129.5 | 75.5 / 82.9 | 176135.2 | 9843.0 |
| short | 8 | 8 | vllm-metal | 64/64 | 0.4 | 106.7 | 128.0 | 61180.4 / 136419.1 | 58.9 / 61.6 | 58.8 / 59.1 | 151459.1 | 11122.3 |
| short | 16 | 16 | llama.cpp | 64/64 | 0.4 | 102.9 | 128.0 | 47299.1 / 125253.6 | 126.1 / 129.3 | 126.3 / 152.0 | 157460.1 | 11253.6 |
| short | 16 | 16 | vllm-metal | 64/64 | 0.4 | 113.4 | 128.0 | 43806.0 / 114934.7 | 110.4 / 115.8 | 109.0 / 111.3 | 142767.8 | 13805.8 |
| short | 16 | 16 | goai | 64/64 | 0.6 | 142.0 | 128.0 | 32940.2 / 89034.7 | 97.0 / 240.4 | 107.2 / 107.9 | 113184.0 | 1930.1 |
| short | 64 | 64 | vllm-metal | 64/64 | 0.5 | 117.6 | 128.0 | 29670.4 / 31545.5 | 418.8 / 438.2 | 423.4 / 510.5 | 138658.3 | 13804.0 |
| short | 64 | 64 | goai | 64/64 | 0.6 | 166.0 | 128.0 | 7382.2 / 22839.2 | 321.5 / 507.7 | 332.2 / 338.0 | 98189.2 | 6487.0 |
| short | 64 | 0 | llama.cpp | 0/0 | — | — | — | — / — | — / — | — / — | — | — |
| structured | 1 | 1 | llama.cpp | 64/64 | 0.5 | 22.6 | 128.0 | 65692.7 / 131144.7 | 34.0 / 36.1 | 33.3 / 34.1 | 132712.8 | 6234.6 |
| structured | 1 | 1 | vllm-metal | 64/64 | 0.4 | 19.6 | 128.0 | 72569.1 / 153035.3 | 34.1 / 77.6 | 33.1 / 211.5 | 153947.2 | 13882.0 |
| structured | 1 | 1 | goai | 64/64 | 0.2 | 7.5 | 128.0 | 191296.2 / 401635.1 | 82.0 / 251.6 | 100.1 / 147.2 | 405343.9 | 3560.5 |
| structured | 2 | 2 | vllm-metal | 64/64 | 0.3 | 16.3 | 128.0 | 143898.8 / 195693.8 | 43.0 / 653.8 | 53.7 / 272.0 | 197763.8 | 10481.8 |
| structured | 2 | 2 | goai | 64/64 | 0.4 | 18.0 | 128.0 | 64556.6 / 164097.3 | 58.8 / 310.2 | 69.0 / 160.6 | 166943.8 | 3574.1 |
| structured | 2 | 2 | llama.cpp | 64/64 | 0.3 | 15.3 | 128.0 | 91413.3 / 194299.9 | 103.3 / 705.8 | 116.8 / 121.9 | 197476.1 | 6639.2 |
| structured | 4 | 4 | goai | 64/64 | 0.5 | 25.2 | 128.0 | 58826.6 / 115287.3 | 92.0 / 343.1 | 123.2 / 138.8 | 118910.2 | 3851.9 |
| structured | 4 | 4 | llama.cpp | 64/64 | 0.5 | 22.2 | 128.0 | 65419.9 / 131927.3 | 115.9 / 1197.3 | 137.1 / 163.4 | 135069.7 | 7434.0 |
| structured | 4 | 4 | vllm-metal | 64/64 | 0.6 | 29.7 | 128.0 | 55536.1 / 102917.0 | 82.1 / 849.4 | 107.1 / 155.0 | 105358.0 | 12210.4 |
| structured | 8 | 8 | llama.cpp | 64/64 | 1.0 | 48.6 | 128.0 | 28977.3 / 58607.3 | 71.4 / 570.3 | 88.2 / 149.1 | 60477.8 | 9276.3 |
| structured | 8 | 8 | vllm-metal | 64/64 | 0.8 | 40.6 | 128.0 | 37318.9 / 73782.0 | 73.0 / 1251.6 | 150.5 / 236.8 | 77834.4 | 13913.2 |
| structured | 8 | 8 | goai | 64/64 | 0.7 | 32.9 | 128.0 | 35722.4 / 85838.3 | 150.8 / 606.5 | 192.3 / 267.2 | 90430.4 | 4111.7 |
| structured | 16 | 16 | vllm-metal | 64/64 | 0.7 | 35.8 | 128.0 | 29388.7 / 76593.4 | 156.6 / 2067.2 | 316.5 / 687.2 | 86018.5 | 13914.7 |
| structured | 16 | 16 | goai | 64/64 | 0.8 | 39.6 | 128.0 | 39203.3 / 72622.8 | 256.2 / 761.9 | 334.3 / 400.5 | 74679.5 | 4507.2 |
| structured | 16 | 16 | llama.cpp | 64/64 | 1.1 | 52.4 | 128.0 | 26318.2 / 53669.5 | 126.0 / 690.2 | 155.0 / 291.2 | 55944.3 | 11675.7 |
| structured | 64 | 64 | goai | 64/64 | 2.1 | 99.7 | 128.0 | 7545.1 / 21706.1 | 319.2 / 430.4 | 326.5 / 373.2 | 30537.3 | 7119.0 |
| structured | 64 | 0 | llama.cpp | 0/0 | — | — | — | — / — | — / — | — / — | — | — |
| structured | 64 | 64 | vllm-metal | 64/64 | 1.1 | 55.5 | 128.0 | 30262.6 / 32213.6 | 432.8 / 7952.4 | 484.5 / 1051.6 | 56941.8 | 14326.1 |
| long | 1 | 1 | vllm-metal | 64/64 | 0.3 | 9.0 | 8192.0 | 129319.0 / 224126.1 | 45.9 / 51.3 | 44.4 / 48.0 | 225513.5 | 13809.1 |
| long | 1 | 1 | goai | 64/64 | 0.2 | 7.2 | 8192.0 | 155884.2 / 281329.3 | 37.4 / 40.0 | 37.4 / 38.2 | 282489.1 | 1320.7 |
| long | 1 | 1 | llama.cpp | 64/64 | 0.3 | 9.3 | 8192.0 | 120698.7 / 216163.1 | 36.4 / 38.8 | 36.4 / 37.8 | 217291.0 | 6176.9 |
| long | 2 | 2 | goai | 64/64 | 0.3 | 10.8 | 8192.0 | 107297.6 / 185156.5 | 58.4 / 61.0 | 58.4 / 59.3 | 186968.2 | 1290.5 |
| long | 2 | 2 | llama.cpp | 64/64 | 0.3 | 8.5 | 8192.0 | 143398.4 / 236782.3 | 62.4 / 1906.5 | 123.3 / 297.3 | 238641.4 | 6629.9 |
| long | 2 | 2 | vllm-metal | 64/64 | 0.3 | 10.3 | 8192.0 | 114650.5 / 194822.9 | 64.4 / 66.6 | 62.5 / 64.0 | 196746.4 | 13126.3 |
| long | 4 | 4 | llama.cpp | 64/64 | 0.2 | 7.7 | 8192.0 | 182584.1 / 262982.5 | 72.9 / 1934.0 | 260.8 / 2101.8 | 265043.9 | 7438.7 |
| long | 4 | 4 | vllm-metal | 64/64 | 0.4 | 11.5 | 8192.0 | 102769.0 / 172471.2 | 94.4 / 105.4 | 91.1 / 97.9 | 175411.8 | 12415.7 |
| long | 4 | 4 | goai | 64/64 | 0.5 | 16.6 | 8192.0 | 75557.2 / 119201.3 | 66.9 / 90.6 | 66.9 / 80.4 | 121275.7 | 1376.0 |
| long | 8 | 8 | vllm-metal | 64/64 | 0.4 | 12.7 | 8192.0 | 94032.1 / 155434.8 | 135.0 / 139.9 | 130.5 / 135.8 | 159478.4 | 13802.9 |
| long | 8 | 8 | goai | 64/64 | 0.8 | 24.4 | 8192.0 | 54341.8 / 79672.3 | 74.9 / 81.4 | 74.8 / 77.1 | 81992.7 | 1658.2 |
| long | 8 | 8 | llama.cpp | 64/64 | 0.2 | 5.3 | 8192.0 | 309816.5 / 385263.3 | 150.4 / 9805.4 | 544.0 / 6551.0 | 387478.0 | 9077.3 |
| long | 16 | 16 | goai | 64/64 | 0.9 | 29.5 | 8192.0 | 45588.8 / 63669.5 | 127.6 / 131.1 | 127.7 / 127.8 | 67628.1 | 2066.3 |
| long | 16 | 16 | llama.cpp | 64/64 | 0.1 | 3.5 | 8192.0 | 499228.9 / 575518.8 | 284.0 / 7480.5 | 1111.3 / 7262.3 | 579506.5 | 11688.2 |
| long | 16 | 16 | vllm-metal | 64/64 | 0.4 | 11.7 | 8192.0 | 93412.2 / 161348.4 | 384.7 / 3191.9 | 468.2 / 687.0 | 172816.3 | 13806.6 |
| long | 64 | 0 | llama.cpp | 0/0 | — | — | — | — / — | — / — | — / — | — | — |
| long | 64 | 64 | vllm-metal | 64/64 | 0.4 | 11.9 | 8192.0 | 96957.3 / 133406.9 | 1402.7 / 11341.3 | 2341.9 / 3568.0 | 169978.9 | 13822.2 |
| long | 64 | 64 | goai | 64/64 | 1.1 | 34.2 | 8192.0 | 45637.9 / 46505.9 | 429.7 / 435.8 | 430.1 / 430.2 | 59842.0 | 4688.9 |
| mixed | 1 | 1 | goai | 64/64 | 0.1 | 25.3 | 128.0 | 303296.9 / 617958.6 | 32.9 / 38.2 | 33.0 / 37.7 | 626397.2 | 1759.5 |
| mixed | 1 | 1 | llama.cpp | 64/64 | 0.1 | 26.3 | 128.0 | 304068.3 / 595384.4 | 34.0 / 41.5 | 34.1 / 39.6 | 604120.3 | 13057.6 |
| mixed | 1 | 1 | vllm-metal | 64/64 | 0.1 | 27.2 | 128.0 | 301037.9 / 575063.8 | 32.3 / 36.5 | 32.1 / 46.8 | 583235.3 | 13813.1 |
| mixed | 2 | 2 | llama.cpp | 64/64 | 0.1 | 27.2 | 128.0 | 285359.8 / 570479.2 | 57.7 / 256.0 | 59.7 / 133.2 | 584355.4 | 12251.7 |
| mixed | 2 | 2 | vllm-metal | 2/64 | 0.1 | 14.4 | 128.0 | 1344.0 / 1356.0 | 96.1 / 278.8 | 102.6 / 102.7 | 27545.1 | 13808.6 |
| mixed | 2 | 2 | goai | 64/64 | 0.1 | 28.1 | 128.0 | 279775.9 / 552085.7 | 52.7 / 220.5 | 54.2 / 206.3 | 565415.7 | 1471.9 |
| mixed | 4 | 4 | vllm-metal | 64/64 | 0.2 | 43.7 | 128.0 | 209196.2 / 351326.0 | 53.4 / 239.5 | 66.4 / 177.8 | 362118.6 | 8663.5 |
| mixed | 4 | 4 | goai | 64/64 | 0.2 | 38.4 | 128.0 | 197143.6 / 399401.1 | 54.6 / 420.9 | 59.4 / 298.5 | 413088.4 | 1292.7 |
| mixed | 4 | 4 | llama.cpp | 64/64 | 0.2 | 49.0 | 128.0 | 158116.4 / 307835.4 | 63.9 / 129.0 | 69.8 / 179.9 | 322798.0 | 12433.9 |
| mixed | 8 | 8 | goai | 64/64 | 0.3 | 66.1 | 128.0 | 98881.4 / 224670.0 | 57.7 / 258.9 | 68.3 / 228.5 | 238994.9 | 1564.9 |
| mixed | 8 | 8 | llama.cpp | 64/64 | 0.3 | 76.8 | 128.0 | 97367.9 / 187882.3 | 71.5 / 142.3 | 76.1 / 194.2 | 205403.5 | 10883.0 |
| mixed | 8 | 8 | vllm-metal | 64/64 | 0.3 | 82.4 | 128.0 | 98769.1 / 176813.8 | 59.0 / 74.6 | 61.8 / 193.5 | 191177.4 | 11215.4 |
| mixed | 16 | 16 | llama.cpp | 64/64 | 0.3 | 74.2 | 128.0 | 87688.7 / 174131.4 | 128.3 / 280.0 | 151.6 / 286.2 | 212895.9 | 11844.3 |
| mixed | 16 | 16 | vllm-metal | 64/64 | 0.3 | 79.8 | 128.0 | 93327.5 / 170144.3 | 113.1 / 323.5 | 132.9 / 273.5 | 197903.1 | 13279.2 |
| mixed | 16 | 16 | goai | 64/64 | 0.4 | 99.5 | 128.0 | 97829.2 / 137489.7 | 98.7 / 302.5 | 109.9 / 263.3 | 157925.1 | 2105.8 |
| mixed | 64 | 64 | vllm-metal | 64/64 | 0.4 | 87.4 | 128.0 | 50999.2 / 71388.9 | 436.0 / 6032.1 | 487.3 / 674.3 | 181177.5 | 13820.9 |
| mixed | 64 | 64 | goai | 64/64 | 0.4 | 109.1 | 128.0 | 7313.8 / 143704.4 | 499.1 / 540.8 | 487.2 / 494.6 | 145503.9 | 6629.1 |
| mixed | 64 | 0 | llama.cpp | 0/0 | — | — | — | — / — | — / — | — / — | — | — |

llama.cpp returned a compute error during warmup at cap 64 in the initial
setup. vLLM-Metal returned errors on 62 of 64 mixed requests at cap 2.

## llama.cpp pool retry

A separate run capped the shared llama.cpp KV context pool at 196,608
tokens and kept the same workload generator and per-sequence context
ceiling. Results below retain the retry's own timings. Only 26 of 64
requests completed in the long workload.

| Workload | Success | Requests/s | Output tok/s | TTFT p50/p99 ms | ITL p50/p99 ms | TPOT p50/p99 ms | E2E p99 ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 64/64 | 0.505 | 129.2 | 22943.7 / 29355.3 | 371.3 / 909.5 | 403.8 / 481.5 | 126006.0 | 18637.9 |
| structured | 64/64 | 1.245 | 59.3 | 22853.9 / 29926.1 | 370.2 / 7417.6 | 413.0 / 1002.5 | 51388.6 | 18744.9 |
| long | 26/64 | 0.035 | 1.1 | 380228.7 / 737429.3 | 6976.5 / 7426.6 | 7082.0 / 7108.7 | 739628.8 | 17604.5 |
| mixed | 64/64 | 0.340 | 84.6 | 51902.8 / 90406.8 | 373.7 / 7439.5 | 529.0 / 1364.9 | 186858.8 | 18877.4 |

See the [serving harness](../internal/benchcompare/serving.md) and
[example manifest](../internal/benchcompare/serve_engines.example.json).
The initial sweep used short, structured, long, and mixed workloads at
concurrency caps 1, 2, 4, 8, 16, and 64. Use 64 requests, an arrival rate
of 32, a context limit of 9,216, one repeat, and seed 1867.
The retry used a llama.cpp-only manifest with a context_pool_limit of
196608, cap 64, and a 720-second request timeout.

The [agent sweep](perf-notes-serving-agent.md) covers 64 three-turn
conversations per engine at each of the same six concurrency caps.

## Rows for follow-up work

| Issue | Relevant workload and concurrency |
| --- | --- |
| [#1859 batched prompt ingestion](https://github.com/jxsl13/goai/issues/1859) | Long at caps 1 and 4 |
| [#1860 chunked prefill](https://github.com/jxsl13/goai/issues/1860) | Mixed at caps 4, 8, and 16 |
| [#1861 paged KV](https://github.com/jxsl13/goai/issues/1861) | Long and mixed at cap 64 |
| [#1862 prefix caching](https://github.com/jxsl13/goai/issues/1862) | [Agent sweep](perf-notes-serving-agent.md) at caps 1, 4, and 16 |
| [#1863 batched speculation](https://github.com/jxsl13/goai/issues/1863) | Short at caps 4 and 16 |
| [#1864 structured output](https://github.com/jxsl13/goai/issues/1864) | Structured at caps 1, 8, and 64 |
| [#1865 CUDA paged decode](https://github.com/jxsl13/goai/issues/1865) | Short and long at cap 64 for a future CUDA run |
| [#1866 HTTP serving](https://github.com/jxsl13/goai/issues/1866) | Short at caps 1 and 4 |
| [#1868 multi-LoRA and scale-out](https://github.com/jxsl13/goai/issues/1868) | Mixed at cap 64 as the base-model comparison |

The capped llama.cpp long result remains in the retry table with its
completion count. CUDA vLLM still requires a CUDA host.

## Masked Metal LoRA at 16 streams

Go 1.27.5 on the M2 Pro ran Qwen3-4B-Instruct-2507 Q4_K_M with
16 paged sequences at a 128-token prefix. The mixed batch assigned
four rows to each of three rank-16 adapters and kept four rows on
the base model. Each adapter covered Q, K, V, attention output, and
all three SwiGLU projections. The final replay interleaved ten
process launches with 15 timed decode steps per launch.

| Decode path | Launches | Median tok/s | Share of base |
| --- | ---: | ---: | ---: |
| Base model | 3 | 341.36 | 100% |
| Original multi-LoRA | 3 | 283.89 | 83.16% |
| Masked input projection | 4 | 294.91 | 86.39% |

The masked projection skips a dot product when both rows in a pair
have zero scale for its output and writes zeros to scratch for
those rows. Nonzero scales are applied in the same dispatch. The
existing output accumulation consumes the result. The earlier
attempt to fuse the mask into output accumulation reached 274.07
tok/s versus 276.42 tok/s for the mixed control in its screening
runs.

Mixed and dense-scale output hashes matched their corresponding
controls at the first and eighteenth decode steps. The ten-launch
repeat followed a pilot with two transient slowdowns. The pilot
also tested dense scales with every adapter active on every row,
which used the existing dispatch and yielded 280.50 versus 277.88
tok/s in one launch per arm. The 16-stream result covers the
multi-LoRA decode throughput target in #1868.

## Skipping unused LoRA projection groups

The Metal batch recorder checks whether any sequence selects an adapter
that contributes to each projection group. An all-zero group skips its
mask upload and both matrix products. Adapted batches keep their residual
addition order, including on layers with no selected adapter.

On an M2 Pro with Go 1.27.5, the Qwen3-4B-Instruct-2507 Q4_K_M
replay used 16 paged sequences, 128 prompt tokens and three loaded
rank-16 adapters. Each result is the median of three process launches
with 15 timed steps after three warm-ups. The base model without
adapters reached 335.40 tokens/s across three control launches.

| Adapter selection | Baseline 877d92694 tok/s | New tok/s | Share of base |
| --- | ---: | ---: | ---: |
| Query only | 311.93 | 325.77 | 97.13% |
| Every third layer | 311.78 | 318.28 | 94.89% |
| All three adapters plus base | 289.87 | 288.76 | 86.09% |

In the first two cases, 12 sequences selected the first adapter and
four selected the base model. The other adapters covered disjoint
projections or disjoint layers. In the last case, each adapter covered
all seven projections and served four sequences. All sampled logits
matched the baseline bit for bit at steps one and eighteen.

## Sharing Metal LoRA factors across QKV layouts

Grouped and separate QKV dispatches now share a single pair of adapter
matrices. The separate path reads the Q, K and V bands with a row stride
and column offset. Gate and up projections retain independent output
matrices. Combining those too reduced the median mixed decode rate to
284.5 tok/s in the initial four-launch screen.

The M2 Pro replay used Go 1.27.5, Qwen3-4B-Instruct-2507 Q4_K_M and
the 16-stream, 128-token setup above. Metal allocation was measured
immediately before and after decoder construction. Subtracting the
2,760,491,008-byte base decoder isolates the adapter cost.

| Adapter layout | Baseline 9c305171b | Shared QKV | Saved |
| --- | ---: | ---: | ---: |
| Three rank-16 adapters on all projections | 759.38 MiB | 587.25 MiB | 172.13 MiB |
| Adapters on disjoint layers | 253.13 MiB | 195.75 MiB | 57.38 MiB |
| Adapters on disjoint targets | 172.13 MiB | 157.50 MiB | 14.63 MiB |

The final three interleaved mixed launches per build yielded medians of
287.76 and 288.48 tok/s respectively, using 15 timed steps per launch.
The latter was 86.28% of the 334.37 tok/s base control. Both sampled
logit hashes matched the baseline in each layout. A key-only fixture
checks the nonzero K offset and the two empty bands against separate
projections.

## LoRA admission with a full paged KV pool

The scheduler and decoder now look up the same prefix hash chain for the
candidate's adapter scales, including server defaults. On a four-page
Metal fixture with two pages of live prompt KV, a second request using
the same adapter attached 64 tokens. Scale zero and the opposite scale
attached none. Only the matching requests passed admission.

An M2 Pro admission microbenchmark with Go 1.27.5 used 512 active pages,
one free page and a 16,384-token common prefix. Medians are from three
300 ms runs per case against `3256b5113`.

| Candidate | Prior decision | New decision | Prior µs/check | New µs/check | New allocations/check |
| --- | --- | --- | ---: | ---: | ---: |
| Base sharing base | admit | admit | 116.44 | 92.62 | 0 |
| Matching adapter mix | queue | admit | 19.60 | 92.28 | 1 |
| Adapter over base | admit | queue | 115.99 | 0.46 | 1 |

The matching mix now verifies all 512 cached pages. The mismatched mix
stops at the first page. All three prior checks allocated about 19 KB
per attempt for a map. The decoder now reuses a byte per committed page.

## Named LoRA selection on M2 Pro

On 2026-12-15 with Go 1.27.5, `go test ./nlp/serve -run '^$' -bench
'^BenchmarkLoRAModelSelection$' -count 5 -benchtime=500ms` measured median
HTTP handler times of 4.019 µs for a named adapter and 4.557 µs for the
equivalent numeric list. Both used 60 allocations per request. This includes
JSON decoding and a one-token test engine, excluding network and GPU time.

A live four-slot llama.go server with Qwen3-4B-Instruct-2507 Q4_K_M and
three synthetic rank-16 adapters produced four distinct greedy completions
for one prompt. Each named adapter and the base model matched the respective
numeric list or empty list with prompt caching enabled. Separately, the
16-stream Metal decode test above (three interleaved launches per arm,
128 prompt tokens, three warm-ups and 15 measured steps) yielded medians
of 289.06 tok/s mixed and 334.25 tok/s base, or 86.48%. This measures
single-device decode. Multi-device scaling remains open in #1868.

## Concurrent prompt reuse with LoRA (#1868)

At `3fe779844`, a six-request Metal batch with identical 70-token
prompts copied 64 tokens across different adapter mixes. Four rows
produced logits that diverged from independent single-sequence runs
with the same weights and scales. This happened with both contiguous
and paged KV. The scheduler now groups by effective scales before
matching tokens. The copied slot keeps its adapter key when it becomes
idle. The regression checks every logit against the independent runs,
including default scales, explicit base weights and a fractional scale.
Only the two followers with matching mixes reuse 64 tokens each.

On M2 Pro with Go 1.27.5, five alternating process pairs ran
`BenchmarkConcurrentPrefixAdapterGroups` for 500 ms per arm with
64 separate 4,096-token prefixes and eight interleaved adapter mixes.
Both arms enforced adapter isolation. Comparing complete 32-token
blocks reduced median grouping time from 663.07 to 204.08 µs. Both
selected 56 forks per iteration and reported zero allocations per
operation. This measures scheduler work before GPU copies.

## Qwen3 reranking on Metal (#1877)

On M2 Pro, the rank-pooled encoder shares a common causal prefix of
at least 32 tokens within a last-row batch. It leaves at least one
private token per sequence, including duplicate inputs. Full embedding
outputs still evaluate each sequence independently.

Go 1.27.5 and llama.cpp b13355 used the same Qwen3-Reranker-0.6B
Q8_0 GGUF (SHA-256
`22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48`)
with four slots, 2,048 context tokens and full GPU offload. Three
interleaved launches per build each timed seven loopback requests to
`/v1/rerank` after exercising all four route spellings. The query asked
for the capital of France. The four documents described Paris, the
Moon, Lyon and Berlin. All runs reported 338 prompt tokens and the
same document order (0, 2, 3, 1). The table shows medians of per-launch
medians.

| Server | Four-document latency | Top score |
| --- | ---: | ---: |
| GoAI before prefix reuse | 203.48 ms | 0.997487 |
| GoAI with prefix reuse | 164.86 ms | 0.997503 |
| llama.cpp b13355 | 103.08 ms | 0.997488 |

Prefix reuse reduced GoAI latency by 19.0% on this request. The
largest absolute score difference from llama.cpp was 0.00055.
This short example does not measure ranking quality across datasets.

### Direct Q8_0 projections for the reranker (#1877)

On M2 Pro, the mapped Q8_0 matrix kernel now covers projections with
a 1,024-wide smaller dimension and at most 6,144 on the other side.
It starts at eight rows. Matrices below 2,048 on the larger dimension
stop at 32 rows, and rectangular projections reaching that dimension
can use up to 128 rows. The kernel packs the input once and reads
quantized weights directly. The four-document example above shares
69 tokens, followed by private suffixes of 14–16 tokens.

We compared `7b299c4da` and the updated GoAI with Go 1.27.5 against
llama.cpp b13356 (`ca09e073d`). All used the same Q8_0 model and
server settings as above. Before each launch and timed series we
required three GPU utilization samples below 5%. We excluded launches
overlapping another inference server or GPU test. Each cell is the
median of three interleaved process medians, in milliseconds.

| Request | Prompt tokens | Previous GoAI | Updated GoAI | llama.cpp | Latency reduction vs llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four short documents | 338 | 166.05 | 63.11 | 103.80 | 39.2% |
| Four extended documents | 498 | 188.12 | 115.87 | 130.77 | 11.4% |
| Twelve documents | 1,148 | 527.03 | 221.98 | 319.48 | 30.5% |

Each launch timed seven short requests and three of each larger case.
The extended case appended four copies of a sentence about public
transport to each document. The twelve-document case cycled through
the four originals, appending one copy of that sentence and the index.
The servers agreed on all document positions and token counts. The
largest absolute score difference between updated GoAI and llama.cpp
was 0.000165 or less. These results cover the three local requests.

### Shared Qwen3 encoder prefixes

GoAI keeps the last causal encoding's token IDs, standalone prefix length
and final normalized row. A new group can reuse the prefix only if both
the tokens and the standalone matrix width match. On a new fork the
encoder rebuilds the boundary from position zero. It records up to four
private suffixes and 512 private rows per Metal command, using the same
KV range in sequence and copying out each final state before reusing
scratch. A longer individual suffix takes the existing single-input path.
For eight documents, two four-suffix submissions took 92.26 ms, compared
with 92.35 ms for one eight-suffix submission. The bound also limits how
many complete layer graphs a single command retains.

The measurements below used Go 1.27.5, Qwen3-Reranker-0.6B Q8_0 on an
M2 Pro with 19 GPU cores and 32 GiB, four slots, a 4,096-token total
context, a 1,024-token batch budget and calibration off. Both arms used
the same running HTTP server. A diagnostic switch ran the prior in-group
implementation or the production encoder. Eight alternating-order pairs
per query length each primed a new query with twelve documents, then sent
changed documents with that query. The median wall times include HTTP,
tokenization and all returned scores.

| Twelve-document request | Previous | Updated | Speedup |
|---|---:|---:|---:|
| Short query, first use | 226.1 ms | 168.2 ms | 1.34× |
| Short query, follow-up | 227.7 ms | 138.5 ms | 1.64× |
| Long query, first use | 762.8 ms | 268.8 ms | 2.84× |
| Long query, follow-up | 759.7 ms | 173.3 ms | 4.38× |

For the short query, the original three groups evaluated 73 prefix rows
each and submitted twelve suffixes separately. The new path evaluated
73 prefix rows once and submitted three groups of suffixes. The follow-up
needed zero prefix rows. For the long query, six groups shared a 415-token
prefix. All 32 paired responses had identical scores and document order.
Separate-process trials on twelve documents measured 317 ms for llama.cpp
b13435 on the short query and 1,337 ms on the long query. Four concurrent
one-document clients completed in 35 ms with GoAI, down from 127 ms.
A separate trace of 40 requests recorded nine two-client and four
three-client GPU submissions. The queue drains ready clients without a
collection delay, following the [TEI batching queue](https://github.com/huggingface/text-embeddings-inference/blob/e5bae877d23aa17f2f5d44717efb0a7c72e7de44/core/src/queue.rs).

Packing all suffix rows into a wider matrix was faster on the short
query, but changed a long-query score by 0.00457. The stock grouped
and individual forwards differed by up to 0.00189 there. Preserving
each suffix shape matched all 108 scores against a control that rebuilt
the same prefix and ran each suffix separately. Sharing can still change
rounding relative to an unsplit single-document pass. Across the tested
short, ambiguous, extended and long-document inputs, ranking order was
unchanged relative to stock GoAI.

Direct Metal tests compare every normalized feature bit for bit at the
same boundary on the Q8_0 reranker and the F16 Qwen3 embedding model.
HTTP embedding comparisons covered 17 vectors each from Qwen3, BERT
and EmbeddingGemma. Minimum cosine against unmodified GoAI was
0.99999990. All BERT and EmbeddingGemma vectors were identical.
The token and suffix caches apply only to causal Qwen3 last-row pooling.

## Queued conversation prefill

Issue [#2430](https://github.com/jxsl13/goai/issues/2430) concerns requests
waiting for a slot. The scheduler looks at up to 16 of them. A candidate
must pass the existing admission and KV capacity checks. Priority comes
first. When a resident match exists, the scheduler divides one plus the
tokens of work processed since enqueue by the remaining prompt tokens.
A shorter estimated reply breaks ties. Equal scores retain arrival order.
After eight bypasses, no later request can pass the older waiter again
until it has had an admission. If it cannot fit, running work drains.

The cache estimate checks adapter identity and the state's restorable
position. In particular a Qwen3.5 token match beyond a live recurrent
checkpoint gives no extra credit. Scoring only inspects memory. A real
reservation can subsequently recover more rows, for example from disk.
[SGLang's prefix ranking](https://github.com/sgl-project/sglang/blob/4d0ad407b9/python/sglang/srt/managers/schedule_policies/rankers/lpm.py)
and its [response-ratio policy](https://github.com/sgl-project/sglang/blob/4d0ad407b9/python/sglang/srt/managers/schedule_policies/rankers/hrrn.py)
motivate the bounded window and the use of processed tokens as a clock.

The deterministic trace submits twelve independent forks before starting
one Metal slot. Alternate two unrelated 512-token prefixes, append five
private tokens per request, and produce one greedy token. The last prompt
row supplies the sampling logits. The first 516 rows count as prefill.
Compare the same client IDs in both arms. Unrelated prefixes and a lone
request are the negative controls. The following fixture exercises the
real paged pool, checks the work counts, and compares all vocabulary rows
on both a dense and a recurrent model.

```sh
go test ./nlp/gpu -run '^TestQueuedConversationsReducePrefill$|^TestQueueBypassesHeadThatCannotFitPagedKV$' -count=1 -v
go test -race ./nlp/gpu -run '^TestQueueWindow' -count=8
```

On a 19-core M2 Pro with 32 GiB and Go 1.27.5, the public HTTP test
used Qwen3.5-0.8B MTP Q4_K_M with speculation disabled, a 768-token
paged pool, 128-row chunks and one slot. One binary ran both policies.
A control restricted the queue window to its first entry. Before each
arm, an unrelated 760-token prompt displaced the previous wave's KV.
Clients sent identical token IDs six milliseconds apart and consumed
one output token each. We alternated arm order, sampled the waiting
count and excluded a pair when another inference process overlapped it.

| HTTP trace | Pairs | FIFO prefill rows | Updated prefill rows | FIFO median | Updated median |
|---|---:|---:|---:|---:|---:|
| Twelve alternating forks | 4 | 5,168–5,680 | 1,072 | 2,238 ms | 598 ms |
| Twelve unrelated prompts | 3 | 6,192 | 6,192 | 2,497 ms | 2,491 ms |
| One unrelated request | 4 | 516 | 516 | 216 ms | 218 ms |

The alternating wave peaked at eleven waiters. HTTP arrival order
occasionally gave FIFO a cache hit. The updated policy served the
burst 3.74× faster and matched all 88 response choices, including token
IDs and log probabilities, across the three workloads. A preliminary
contended series also changed the unrelated workload's latency by
nearly 2× despite identical work counts, which motivated the occupancy
check. In separate reversed-order process runs, the alternating burst
took 2,557 ms on the original server, 657 ms on the candidate and
1,103 ms on llama-server b13435. Those independent process timings
do not control host load as closely as the paired table.

With deterministic enqueue order and one slot, TinyLlama-1.1B Q4_K_M
and Qwen3.5-0.8B both fell from 6,192 to 1,072 evaluated rows with
contiguous and with paged KV. Every per-request vocabulary row was
byte-identical to FIFO. In a separate two-slot Qwen3.5 trace, twelve
four-token completions from four conversations fell from 3,120 to
1,072 evaluated prompt rows. All 48 complete vocabulary rows matched.
A single-slot hybrid HTTP control without a checkpoint at the 512-token
fork reused zero tokens under both policies. Queue ordering only helps
when the decoder can restore the requested state.

## Qwen3.5 image requests on M2 Pro, December 16, 2026

The local chat endpoint served Qwen3.5-2B-Q4_K_M with its F16 projector,
all layers on Metal, one slot and a 4096-token context. GoAI used Go 1.27.5
with calibration off. Each process warmed up once, then alternated three
pairs of solid red (224 × 224) and blue (320 × 200) PNGs as data URLs.
The prompt was “What color is this image? Answer with one word.” Temperature
was zero, thinking and prompt caching were off, and the limit was 12 tokens.
The second pass reversed process order. Times include the HTTP round trip.

| Server | Red median (6) | Blue median (6) | Overall median (12) |
| --- | ---: | ---: | ---: |
| GoAI 143c59a8e | 668 ms | 751 ms | 716 ms |
| GoAI with mapped F16 and parallel GELU | 288 ms | 322 ms | 313 ms |
| llama.cpp b13358 (08c00f2be) | 175 ms | 182 ms | 182 ms |

Every answer matched the color ignoring case. All servers counted 74 and 85
prompt tokens respectively. Relative L2 error in the projected features
against the original GoAI path was 5.21e-5 and 4.68e-5 or less. Parallel
GELU reproduced the serial Metal path byte for byte. These two fixtures
check request latency and basic image handling, not general visual accuracy.

### Recording the vision encoder on Metal

A second sweep used the same settings, models and releases. It ran the
recorded encoder, the eager baseline and llama.cpp, then reversed that
order. Each process answered one warmup request and six measured requests.
The recorded path keeps the residual stream on Metal for all 24 blocks
and reuses the mapped F16 weights across requests.

| Server | Red median (6) | Blue median (6) | Overall median (12) |
| --- | ---: | ---: | ---: |
| GoAI e93524ec7 | 281 ms | 301 ms | 299 ms |
| GoAI recorded encoder | 173 ms | 173 ms | 173 ms |
| llama.cpp b13358 | 178 ms | 182 ms | 182 ms |

All 36 answers and prompt counts matched the previous sweep. The 42%
latency reduction against the eager baseline includes the full request.
The 5% lead over llama.cpp applies only to these two fixtures and this
configuration. Shader compilation can increase first-use latency.

Projected features had relative L2 errors of 3.75e-5 (red), 2.76e-5
(blue) and 2.83e-5 (480 × 320 checkerboard with color gradients) against
the eager baseline. Reusing the device weights preserved the recorded
features byte for byte on the two solid images.

## Continuous batching switches on M2 Pro (#1877)

Compare `9d56d20ae` and the revised scheduler with llama-server b13418
(`b06819177`). The upstream help matches the previous b13417 fixture
byte for byte. The parent accepted both switches and always mixed
incoming prompt rows into ongoing decode work. With `-nocb` the revised
scheduler defers prompts while any generated token is ready to decode.

Use Go 1.27.5, Qwen3.5-2B Q4_K_M on the 19-core M2 Pro, two slots,
4096 context tokens, greedy streaming completions, no prompt reuse,
no speculation and no multimodal projector. Disable GoAI calibration
and use full GPU offload and flash attention for llama-server. Request
128 output tokens with this prompt including a final newline.

```text
Print the numbers from one to one thousand in order, writing each integer on its own line.
1
2
3
```

After the eighth nonempty text event, request eight tokens for
`"Report the last item in this list.\n" + "apple banana fruit tree " * 128 + "\nLast item:"`.
The two prompts used 26 and 525 tokens. Run parent off, llama-server
off, llama-server on, parent on, revised on, revised off and then reverse
the order. Discard one warmup per process. Report medians over six pairs
for the longest gap between text events in the first stream and time
to first text for the second request.

| Server | Switch | Longest gap ms | Second request TTFT ms |
| --- | --- | ---: | ---: |
| Parent | -cb | 32.38 | 562.54 |
| Parent | -nocb | 32.38 | 561.16 |
| Revised | -cb | 32.44 | 564.34 |
| Revised | -nocb | 9.71 | 1489.72 |
| llama-server | -cb | 372.87 | 455.46 |
| llama-server | -nocb | 11.49 | 1630.12 |

All measured response hashes matched. With batching disabled, both
the revised server and llama-server sent the second request's first
text after the first stream's last text in every measured pair.
With batching enabled the streams overlapped throughout the comparison.

## Idle slot prompt similarity on Metal (#1877)

Compare `7accd1efa` with the revised server and llama-server b13418
(`b06819177`) on M2 Pro using Go 1.27.5 and Qwen3-4B-Instruct-2507
Q4_K_M. Use two slots, 4096 total context tokens, contiguous KV,
one greedy output token and no speculation. Disable GoAI calibration.
Keep GoAI's default idle slot budget. Use `--cache-ram 0` on llama-server
to disable its separate RAM cache. That flag on GoAI would also discard
the idle slots under test.

Submit A, B and A sequentially. In trial i starting at zero, A contains
256 consecutive token IDs starting at 1000 + 300i. B keeps the first
128 tokens and appends 128 consecutive IDs starting at 3000 + 300i.
Use two processes per threshold in opposite threshold orders and
discard the first of four trials per process. Report medians over six
trials. Total time is the median sum of all three request durations.

| Server | -sps | Cached tokens A/B/A | B ms | Returning A ms | Total ms |
| --- | ---: | --- | ---: | ---: | ---: |
| Parent | 0.49 | 0/128/128 | 221.77 | 221.35 | 892.01 |
| Revised | 0.49 | 0/128/128 | 221.82 | 221.62 | 892.81 |
| llama-server | 0.49 | 0/128/128 | 229.97 | 228.57 | 890.56 |
| Parent | 0.50 | 0/128/128 | 221.95 | 221.78 | 892.85 |
| Revised | 0.50 | 0/0/255 | 448.50 | 19.88 | 917.12 |
| llama-server | 0.50 | 0/0/255 | 431.40 | 20.24 | 882.65 |

All responses matched. Exactly half the prompt matches, so a threshold
of 0.50 preserves the first slot for A while B uses the other slot.
This improves the return visit but adds 2.7% to the parent's total on
this workload. A separate zero-threshold run on both servers reused
0/0/255 tokens by slot recency. The GoAI CLI default of 0.10 reused
0/128/128. Shared pages remain eligible independently of slot selection.

## Fixed Metal slots with the RAM cache disabled (#1877)

Repeat the preceding Qwen3-4B-Instruct-2507 Q4_K_M A/B/A trace on
the M2 Pro with Go 1.27.5, this time setting `--cache-ram 0` on
every server. Compare `e07083723`, the revised build and llama-server
b13418 (`b06819177`). Use two fixed slots and 4096 total context tokens
with unified KV disabled. Run parent and llama-server at 0.50, then
both at 0.49, then revised at 0.49 and 0.50. Reverse this order for
the second pass. Discard one warmup triple per process. Report medians
over six triples for each setting.

| Server | -sps | Cached tokens A/B/A | B ms | Returning A ms | Total ms |
| --- | ---: | --- | ---: | ---: | ---: |
| Parent | 0.49 | 0/0/0 | 448.61 | 449.78 | 1345.56 |
| Revised | 0.49 | 0/128/128 | 221.40 | 221.28 | 891.09 |
| llama-server | 0.49 | 0/128/128 | 230.02 | 229.26 | 890.87 |
| Parent | 0.50 | 0/0/0 | 449.74 | 449.79 | 1349.12 |
| Revised | 0.50 | 0/0/255 | 449.42 | 20.23 | 918.99 |
| llama-server | 0.50 | 0/0/255 | 431.52 | 20.31 | 882.96 |

Fixed slots retain their token IDs and already reserved KV. The zero
budget still disables extra prompt snapshots. At 0.49, a single fixed
slot also reused 0/128/128 tokens. With two slots, enabling unified
KV or disabling prompt reuse each yielded 0/0/0. These three controls
used one process each. All 180 one-token responses including warmups
matched across the corresponding prompts. The results cover contiguous
slot reuse and leave shared-pool eviction unchanged.

## Small positive RAM limits on fixed Metal slots (#1877)

Repeat the preceding M2 Pro Qwen3-4B-Instruct-2507 Q4_K_M test with
Go 1.27.5 and `--cache-ram 1` on all servers. At `b7545deab`, raising
the limit from zero to one MiB discarded every fixed prefix. The
budget charged KV that the decoder could never return to the allocator.
The revised scheduler charges extra recurrent snapshots on fixed slots
and leaves the shared-page accounting unchanged.

| Server | -sps | Cached tokens A/B/A | B ms | Returning A ms | Total ms |
| --- | ---: | --- | ---: | ---: | ---: |
| Parent | 0.49 | 0/0/0 | 449.39 | 449.78 | 1346.63 |
| Revised | 0.49 | 0/128/128 | 221.77 | 221.91 | 893.01 |
| llama-server b13418 | 0.49 | 0/128/128 | 230.06 | 229.05 | 891.30 |
| Parent | 0.50 | 0/0/0 | 449.49 | 449.88 | 1348.65 |
| Revised | 0.50 | 0/0/255 | 447.37 | 20.18 | 916.60 |
| llama-server b13418 | 0.50 | 0/0/255 | 431.96 | 20.40 | 884.09 |

All 180 responses including warmups and controls matched the corresponding
one-token outputs. At 0.49 a single contiguous slot reused 0/128/128
tokens. The unified pool and prompt-disabled controls each reused zero.
One 32-token page at 144 KiB per token exceeds this shared-pool budget.

## Avoiding oversized recurrent snapshots on fixed slots (#1877)

On M2 Pro, one Qwen3.5-9B Q4_K_M recurrent snapshot occupies
50.25 MiB. At `658491974`, fixed slots copied snapshots during prefill
even when the entire idle cache budget could not retain one. The
revised scheduler budgets the checkpoint positions before copying.
It keeps the prompt chunk boundaries to preserve projection rounding.
Shared KV still uses its existing policy because live requests can
share its checkpoints.

Use Go 1.27.5, the Step 0 Qwen3.5-9B Q4_K_M checkpoint (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`)
and the preceding 256-token A/B/A trace. Use two fixed slots, 4096
total context tokens, `-cms 32 -sps 0.49`, speculation off and one
greedy output token. Disable GoAI calibration. Use llama-server b13418
(`b06819177`) with full offload and flash attention. Run two processes
per setting, discard the first triple per process and report the
median of the remaining 12 loopback requests. All returned the same
text for each corresponding request and reported no reused tokens.

| Idle budget | Parent ms | Revised ms | llama-server ms |
| --- | ---: | ---: | ---: |
| 1 MiB | 834.01 | 807.19 | 900.14 |
| 64 MiB | 828.38 | 808.25 | 900.23 |

As a control, replace B with A and run one process per GoAI setting.
Both builds reused 255 tokens on all four timed repeat visits at
64 MiB. Their median latency was 34.26 ms before and 33.91 ms after.
At 1 MiB neither build reused a checkpoint. These measurements cover
prompt processing with frequent checkpoint boundaries.

## Reusing a parked recurrent state across live requests (#1877)

On `aed3df82d`, prompt similarity hid the spare slot needed to keep
a parked state available for a second follower. Separately, releasing
an unrelated slot charged the active leader's pages against the idle
budget before checking whether the parked state fit. Admission could
also count a parked hit even when slot selection would skip it.

On M2 Pro with Go 1.27.5 and Qwen3.5-2B Q4_K_M, open three slots with
512 positions each and 2048 shared KV tokens. For trial i starting at
zero, prefill 256 consecutive token IDs starting at 1000 + 300i. Park
the state, then evaluate token 11 on the leader. Keep it live while
two more sequences request the same prefix and token. Keep the first
follower live until the second finishes. Time both reservations,
any missing prefill, the two logit evaluations, downloads and checks.

Run parent, revised, revised, parent. For each case discard the first
of five trials per process. Report the median of eight timed pairs.
The similarity case uses the CLI threshold of 0.10. The budget case
uses the library's reusable-prefix policy and releases an unrelated
slot with exactly one recurrent state's worth of idle budget. The
control uses that policy without trimming. This decoder test explicitly
parks a boundary to isolate restoration from scheduler placement.

| Case | Parent hits (tokens) | Revised hits (tokens) | Parent ms | Revised ms |
| --- | --- | --- | ---: | ---: |
| Similarity | 256, 0 | 256, 256 | 210.22 | 23.32 |
| Idle budget | 0, 0 | 256, 256 | 397.96 | 23.28 |
| Control | 256, 256 | 256, 256 | 22.97 | 22.96 |

All 120 follower logit vectors were finite and matched the corresponding
leader bit for bit. These timings apply to overlapping requests with an
available parked boundary. They exclude the initial prefill.

## Prompt similarity ties with recurrent checkpoints (#1877)

On `d7ad3355c`, an idle slot could tie a parked checkpoint on common
prefix length even though its recurrent state had advanced beyond the
match. Selecting the earlier slot forced a shorter restore. Prefer the
verified parked checkpoint in this tie and omit losing idle slots when
checking whether the shared pages fit.

Use Go 1.27.5 on M2 Pro with Qwen3.5-9B Q4_K_M (SHA-256
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`).
Use four slots, 12288 shared context tokens, checkpoint spacing 64,
greedy sampling, EOS ignored and speculation off. Disable GoAI
calibration. Use llama-server b13418 (`b06819177`) with unified KV
and 12288 tokens per slot.

For trial i = 0, 1, 2, stream 96 output tokens from 512 IDs
`1000 + (17*j + 301*i) % 8192` starting at j = 0, followed by 3000.
After the first nonempty text event, issue three sequential four-token
requests. Each shares the first 320 IDs and appends 32 copies of
2000, 2001 or 2002 respectively, then 3000. All three finished before
the original stream ended. Run parent, llama-server, revised, revised,
parent. Medians cover six trials per GoAI build and three for llama-server.

| Server | Reused tokens per follower | Second request ms | Three followers ms | Remaining leader ms |
| --- | --- | ---: | ---: | ---: |
| Parent | 320, 256, 320 | 630.98 | 1383.60 | 3632.28 |
| Revised | 320, 320, 320 | 375.02 | 1127.06 | 3466.08 |
| llama-server | 0, 0, 0 | 1536.23 | 4624.85 | 7249.69 |

All 15 leader and 45 follower texts matched their corresponding parent
responses. Timings start after the first leader event. The comparison
includes differences in cache hits. In a separate serial replay of the
five-branch protocol in the calibration notes with 64-token spacing,
mean total time for five follow-ups fell from 1320 to 1149 ms at 320
shared tokens and from 1304 to 1130 ms at 192. All revised branches
reused the full shared prefix in both processes.

## Restoring a checkpoint behind a longer history (#1877)

Repeat the preceding M2 Pro Qwen3.5-9B HTTP test on `2957a49f2` and
the revised build. Share 328 tokens and append 24 copies of the branch
ID before the final token. Both builds see an idle history matching
328 tokens, but its recurrent state has already advanced past that
position. The parent skipped a valid checkpoint at 320 tokens and
replayed from 256. Select the longest qualifying parked checkpoint
when the winning history cannot rewind and has no equally useful
private snapshot. Use the same selection for KV admission.

| Server | Reused tokens per follower | Second request ms | Three followers ms | Remaining leader ms |
| --- | --- | ---: | ---: | ---: |
| Parent | 320, 256, 320 | 629.64 | 1381.61 | 3626.05 |
| Revised | 320, 320, 320 | 376.71 | 1129.51 | 3466.21 |
| llama-server b13418 | 0, 0, 0 | 1549.52 | 4638.21 | 7262.76 |

The six revised sets of three follow-ups finished 18.2% sooner by
median time. Every follower finished while the leader was generating.
All 15 leader and 45 follower texts matched across corresponding runs.
The comparison includes different cache hit rates and excludes initial
leader prefill. In the serial control, extend the shared prefixes to
328 and 200 tokens, again using 24 branch IDs. Mean time for five
follow-ups fell from 1331 to 1139 ms and from 1307 to 1132 ms
respectively. All revised texts matched the parent.

## Exact repeats after recurrent snapshot eviction (#1877)

On `87beb4bdc`, a full input match hid a shorter checkpoint even
though the target needed to replay the last token. The revised slot
selection and admission checks use the decoder's actual reuse limit.
A separate draft can still consume the entire input. When the shared
snapshot budget fills, GoAI can also copy the checkpoint for the last
complete page before the replay token to an empty slot or an older
parked state. This uses existing recurrent storage and pins no KV pages.

Use the preceding Qwen3.5-9B Q4_K_M setup on M2 Pro with Go 1.27.5,
16 slots, 12288 shared context tokens, 64-token checkpoint spacing
and one greedy output token per HTTP request. For each i = 0, 1, 2
send A, B, A, A in sequence. A contains 512 tokens
`1000 + (17*j + 301*i) % 8192` and a final 3000. B contains 320 tokens
`15000 + (13*j + 733*i) % 8192` and a final 3001. Index j starts at
zero. B needs five checkpoints, displacing A's snapshots on GoAI.
Report medians over all six trials per build from two fresh processes.

| Build | Tokens reused on return | Returning A ms | Immediate repeat ms | Four requests ms |
| --- | ---: | ---: | ---: | ---: |
| Parent | 0 | 1448.01 | 34.56 | 3850.34 |
| Replay limit only | 320 | 557.82 | 34.19 | 2953.89 |
| Revised | 512 | 35.49 | 34.06 | 2438.25 |
| llama-server b13418 | 509 | 72.06 | 64.07 | 2959.78 |

All corresponding one-token texts matched. With four slots and one
process per GoAI build, the three return visits reused 320, 0 and 0
tokens on both builds. Median return latency was 1440.18 ms before
and 1438.28 ms after. The gain depends on available idle state.

## Idle slot age after generation (#1877)

Repeat the preceding Qwen3.5-9B A/B/A/A experiment with four slots
on M2 Pro using Go 1.27.5. At `dff605e36` a slot kept its admission
timestamp even after later checkpoints had been parked during prefill.
The next unrelated request could reclaim the just-completed history
before its replay boundary could be saved. Refresh the slot's age when
publishing the consumed tokens. This also handles concurrent requests
that finish in the opposite order from admission.

Run parent, llama-server b13418, revised, then reverse that order.
Each process serves three trials. Medians include all six per build.

| Build | Returning A hits by trial | Returning A ms | Immediate repeat ms | Four requests ms |
| --- | --- | ---: | ---: | ---: |
| Parent | 320, 0, 0 twice | 1444.52 | 34.24 | 3820.19 |
| Revised | 512 every time | 35.10 | 34.08 | 2429.60 |
| llama-server b13418 | 509 every time | 71.72 | 64.06 | 2962.23 |

All corresponding one-token texts matched. The four-request median
fell 36.4%. This trace exercises checkpoint eviction with spare slot
state and does not measure sustained decode throughput.

Repeat the longer-history branch control above with 328 and 200 shared
tokens. Both GoAI builds reused 320 and 192 tokens respectively on
all five follow-ups in two processes. Mean five-request totals changed
from 1144.65 to 1154.06 ms and from 1130.93 to 1132.32 ms. During
the 96-token leader request, the median for three 328-token-prefix
follow-ups across three trials changed from 1129.46 to 1129.93 ms.
Both builds reused 320 tokens per follower. All control texts matched.

## Partial-page repeats and continuations (#1877)

Repeat the four-slot Qwen3.5-9B A/B/A/A experiment above on M2 Pro
with Go 1.27.5. At `d7f34d323`, evicting an unaligned private snapshot
left a reusable full-page checkpoint. Replaying the partial page cost
up to 31 extra rows. The revised decoder copies the recurrent state
and writable tail in one submission when a spare slot and a free page
are available. The original slot remains available for continuations.

Use four trials per process. Extend the initial 512 IDs of A by 1, 8,
16 and 31 IDs respectively using the same formula before appending
3000. Run two processes per build. The table reports medians across
eight trials. The b13432 llama-server binary is commit `34100709e`.
Its macOS arm64 help output matched the b13418 fixture byte for byte.

| Server | Reused tokens on return | Return ms | Immediate repeat ms | Four requests ms |
| --- | --- | ---: | ---: | ---: |
| Parent | 512 in all cases | 84.03 | 84.51 | 2615.18 |
| Revised | 513, 520, 528, 543 | 34.28 | 34.13 | 2486.02 |
| llama-server b13432 | 510, 517, 525, 540 | 71.88 | 64.12 | 3029.04 |

All corresponding one-token texts matched. Median return time fell
59.2% and the median for all four requests fell 4.9%. As a control,
append IDs 81, 82 and 83 to both return visits in one process per
GoAI build. Median first extension time changed from 75.78 to 76.07 ms
with identical hits and texts. Rewinding the original slot in place
instead had lost one cached token on each extension and raised the
31-row case from 75.62 to 104.63 ms, so that variant was discarded.

In a separate five-branch run, both GoAI builds reused 320 and 192
tokens on every respective follow-up, with matching texts. The
five-request totals changed from 1194 to 1141 ms and 1133 to 1137 ms.

## Two-slot recurrent replay under snapshot pressure (#1877)

On M2 Pro, the Qwen3.5-9B checkpoint fits five recurrent snapshots in
256 MiB. With two slots, a second prompt can take all five buffers
while neither slot is available for a parked copy. At `6662cdb52` this
evicted the first prompt's final state. The revised policy can recycle
a periodic checkpoint to retain the latest idle prompt, provided no
active sequence has reached the length of that completed history.
It prefers older idle boundaries, then the most recent periodic stop
in a running prefill. Known forks, reused boundaries and prompt ends
are excluded from the alternative victims.

Repeat the preceding M2 Pro test with Go 1.27.5, two slots, 12288 shared
context tokens and 64-token checkpoint spacing. Use A/B/A with 32 greedy
output tokens per request. Extend the initial 512 IDs of A by 0, 8, 16
and 31 IDs before its final token. Use four trials per process and two
processes per build. The table shows medians across eight trials.

| Server | Tokens reused on return | Returning A ms | Three requests ms |
| --- | --- | ---: | ---: |
| Parent | 0 in all cases | 2472.86 | 6824.83 |
| Revised | 512, 520, 528, 543 | 1013.31 | 5383.77 |
| llama-server b13432 | 509, 517, 525, 540 | 1131.34 | 6171.91 |

All corresponding texts matched. The revised three-request median fell
21.1%. In the two-slot five-branch control with 328 and 200 shared
tokens, both GoAI builds had identical hits and texts. Mean totals
across two processes changed from 1312 to 1314 ms and 1305 to 1306 ms.

To measure the cost of the displaced checkpoint, use four output tokens,
no extra IDs in A and replace the return request with the first 64, 128,
192 or 256 IDs of B, then 32 copies of 5000+i and ID 3002. Run each once
in that order. The first three retained their full prefixes. At 256 the
revised server reused 192 tokens and latency rose from 226.50 to 400.69 ms.
The additional 64 rows are the cost of retaining A for an exact return
when B has no known branch at that position.

## Queued prompt branches during active decode (#1928)

At `d831d3b2f`, the scheduler looked for a shared prefix with the
queue head only when a single request was running. The revised
scheduler considers unfinished prompt evaluations after live prefix
sharing and selects the longest eligible match. The queue order and
checkpoint budget stay unchanged. A future request that has not yet
arrived cannot influence which boundaries the scheduler retains.

Use Go 1.27.5, M2 Pro, Qwen3.5-9B Q4_K_M, two slots, 12288 shared
context tokens and 64-token checkpoint spacing. Disable speculation
and GoAI calibration. Use greedy sampling with EOS ignored. Run
parent, llama-server b13433 (`77aef257b`), revised, then reverse.
The llama-server help fixture matched b13432 byte for byte.

In trial i starting at zero, stream 96 output tokens from 32 copies
of ID 24000+i. After the first text event submit a 641-token prompt
containing 640 IDs `1000 + (17*j + 301*i) % 8192` starting at j = 0
and a final 3000. After 100 ms submit a branch with the first n IDs,
32 copies of 2000+i and a final 3000. Request four tokens from each.
Use n = 256, 264, 320 and 256 in that order. Both requests finished
before the initial stream ended in all trials. Report medians over
eight trials per build. Pair and remaining stream times start at
submission of the 641-token request. Branch time includes queueing.

| Server | Reused tokens by trial | Branch ms | Pair ms | Remaining stream ms |
| --- | --- | ---: | ---: | ---: |
| Parent | 192, 192, 320, 192 | 3254.29 | 3364.68 | 4973.57 |
| Revised | 256, 264, 320, 256 | 3001.76 | 3112.01 | 4814.13 |
| llama-server b13433 | 125 in all cases | 3419.41 | 3527.19 | 6360.78 |

All corresponding texts matched, including the 96-token streams.
At 256 shared tokens the median pair time fell from 3364.68 to
3115.62 ms. With the already cached 320-token branch the change
was 3122.57 to 3114.36 ms. The earlier serial eviction trade-off
still applies when the branch arrives after prefill.

### Rechecking the next prompt after admission (2026-12-17)

On a 32 GiB M2 Pro with Go 1.27.5, compare c9e86e8bc,
the queue change and llama-server b13435 (0c93da0d7) on
Qwen3.5-9B-Q4_K_M.gguf. Use two slots, 12288 context, 64-token
microbatches, greedy sampling, ignored EOS and no speculation.
Disable GoAI calibration and use unified KV with 12288 per slot
in llama-server.

After the first text from a seven-token stream, submit a 641-token
prompt. Queue an unrelated 16-token prompt requesting 80 outputs
65 ms later, then a branch another 55 ms later. The branch shares
256, 264, 320 or 256 tokens and adds 33 tokens. Both related
requests generate four tokens. When the short stream ends, the
unrelated request takes its slot and the branch becomes first in line.

Medians over two passes of four trials per server. Pair time starts
at main submission and ends when both related requests finish.
Individual times include waiting from each submission.

| Server | Reused tokens per pass | Main ms | Branch ms | Pair ms | Unrelated ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Parent | 192, 192, 320, 192 | 2785.65 | 3235.67 | 3371.79 | 4645.73 |
| Revised | 256, 264, 320, 256 | 2783.91 | 2985.98 | 3126.72 | 4506.84 |
| llama-server b13435 | 125 each | 2658.17 | 3513.51 | 3653.07 | 6203.17 |

All corresponding texts matched. The revised pair finished 7.3%
sooner than the parent and 14.4% sooner than llama-server.
llama-server finished the main request sooner. These results cover
queue rotation during prefill. They do not measure auto-calibration
or eliminate the serial checkpoint eviction trade-off.
A separate four-trial pass after guarding against preempted requests
returning to the queue reproduced all hits and texts at 3123.60 ms
median pair time.

### TCP listener handover on M2 Pro (#1877)

On macOS arm64 with Go 1.27.5, start two routers against an empty
model directory on the same IPv4 loopback address. At `414b92453`
the second bind failed even with `--reuse-port`. Both the revised
server and llama-server b13435 (0c93da0d7) rejected a second bind by
default. With either `--reuse-port` or `LLAMA_ARG_REUSE_PORT=1`,
both served 100 fresh health connections during overlap and another
100 after the first process exited.

Repeat with Qwen3.5-2B-Q4_K_M.gguf
(SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`),
one slot per process, 1024 context, speculation and projector off,
GoAI calibration off. Send five token IDs (1000, 1234, 259, 1673,
301) to /v1/completions with prompt caching disabled, temperature
zero, ignored EOS and eight outputs. Warm up once after each start.
Time four sequential requests before overlap, four during overlap
and four after the first process exits. Run GoAI, llama-server,
llama-server, GoAI. Median wall time in ms over eight requests per
stage follows.

| Server | First alone | Both listening | Second alone |
| --- | ---: | ---: | ---: |
| llama.go | 85.21 | 85.33 | 85.21 |
| llama-server b13435 | 102.88 | 101.50 | 102.80 |

All 48 measured texts matched. This checks handover between requests.
It does not measure load balancing, parallel throughput or continuity
of an in-flight response when its server exits.

### Unified Metal slots with no extra RAM cache (#1877)

Repeat the idle slot similarity A/B/A trace on the 19-core M2 Pro
with Go 1.27.5, Qwen3-4B-Instruct-2507 Q4_K_M
(SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`),
two slots, 4096 context, unified KV and `--cache-ram 0`. Use one
greedy output, no speculation, no projector and GoAI calibration off.
Compare `f3d2255aa` with the revised binary and llama-server b13435
(0c93da0d7). Discard one warmup triple in each of two processes per
setting. Times are medians over six triples. Total is the median
of each triple's sum.

| Server | -sps | Cached tokens A/B/A | B ms | Returning A ms | Total ms |
| --- | ---: | --- | ---: | ---: | ---: |
| Parent | 0.49 | 0/0/0 | 448.73 | 449.35 | 1347.60 |
| Revised | 0.49 | 0/128/128 | 224.27 | 224.40 | 897.36 |
| llama-server | 0.49 | 0/128/128 | 230.67 | 229.69 | 893.25 |
| Parent | 0.50 | 0/0/0 | 448.81 | 449.14 | 1345.31 |
| Revised | 0.50 | 0/0/255 | 447.40 | 20.67 | 913.72 |
| llama-server | 0.50 | 0/0/255 | 431.92 | 21.07 | 885.32 |

At 0.49 the common half exceeds the threshold, so B rewrites the
first slot. At 0.50 it uses the other slot and A can replay just
its last token. The revised server retained no detached KV pages
or extra snapshots in the dense and recurrent fixture tests. It
kept zero hits with `--no-cache-prompt`. All corresponding output
texts matched. llama-server remained faster over the whole triple.

### Idle slot selection with a one MiB RAM cache (#1877)

Repeat the preceding M2 Pro Qwen3-4B-Instruct-2507 Q4_K_M A/B/A
test with Go 1.27.5, unified KV and `--cache-ram 1`. A 32-token
page needs 4.5 MiB. On `7043ac3c0` even the most recent slot lost its
KV before the next request could select it. The revised server
selects first, then charges unselected idle slots against the budget
unless `--no-cache-idle-slots` is set.

Times in ms are medians after discarding one warmup triple per
process. Each process contributed three measured triples.

| Server | -sps | Cache idle slots | Triples | Hits A/B/A | Returning A | Total |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| Parent | 0.49 | default | 6 | 0/0/0 | 450.09 | 1348.84 |
| Revised | 0.49 | default | 6 | 0/128/128 | 223.30 | 897.82 |
| llama-server b13435 | 0.49 | default | 6 | 0/128/128 | 229.64 | 892.83 |
| Parent | 0.50 | default | 3 | 0/0/0 | 449.36 | 1348.61 |
| Revised | 0.50 | default | 3 | 0/0/0 | 449.62 | 1349.33 |
| llama-server b13435 | 0.50 | default | 3 | 0/0/0 | 432.57 | 1295.98 |
| Revised | 0.50 | off | 6 | 0/0/255 | 20.48 | 914.44 |
| llama-server b13435 | 0.50 | off | 6 | 0/0/255 | 21.12 | 884.93 |

At 0.50 the default selects a different slot for B. The first
slot exceeds the budget and gets reclaimed. With idle caching off,
A stays resident until the pool needs space. At 0.49 both servers
also reused 0/128/128 with idle caching off. With prompt caching
disabled GoAI reused zero. All 192 responses including controls and
warmups matched their corresponding texts. The revised server was
still slower over the full triple than llama-server.

### Evaluating DRY penalties once per candidate (#1877)

On top of the linear suffix scan in `55f2b6035`, choose the strongest
match length for each candidate before evaluating the power. A base
below one favors shorter matches. Round the penalty to float64 before
subtraction to preserve the same result on ARM64 with fused arithmetic.

On M2 Pro with Go 1.27.5 and CGO disabled, run the linear arm of
`BenchmarkDRYLongHistory` for 300 ms per case and three repetitions
per process. Run parent, revised, revised, parent. Median time per
16,384-token history in microseconds follows.

| Input | Parent | Revised |
| --- | ---: | ---: |
| Constant | 1029.29 | 133.87 |
| Period 16 | 111.23 | 61.03 |
| Period 16 with a breaker | 61.35 | 60.94 |
| Mixed | 38.01 | 38.24 |

These timings include clearing 32,000 logits and exclude model
inference. Mixed histories saw no material benefit. The direct
suffix oracle matched bit for bit across 600 generated cases,
including overlapping matches, breakers and invalid candidate IDs.
