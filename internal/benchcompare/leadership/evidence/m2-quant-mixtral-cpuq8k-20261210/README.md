# Prepared CPUQ8K Mixtral decode on Apple M2 Pro

The updated GoAI decoder reached **3,053.34 tokens/s** and llama.cpp b13132 reached **2,979.54 tokens/s** at each implementation’s best tested budget, four workers. The prior GoAI decoder reached 2,692.28 tokens/s at that budget. This is a batch-one CPU comparison on a deterministic, untrained four-layer Mixtral fixture with fixed input IDs. [Raw timings](timings.json) · [Source revisions, runtime and digests](manifest.json)

| Workers | Prior GoAI, ms | Updated GoAI, ms | llama.cpp, ms | Updated / prior throughput | Updated / llama.cpp throughput |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.647 | 30.782 | 35.566 | 1.093× | 1.155× |
| 4 | 23.772 | 20.961 | 21.480 | 1.134× | 1.025× |
| 8 | 23.958 | 21.009 | 31.797 | 1.140× | 1.514× |
| 12 | 23.437 | 21.054 | 39.261 | 1.113× | 1.865× |

Each time covers 64 successive single-token decode calls. The updated GoAI decoder won 21 of 24 round-and-worker comparisons with prior GoAI and 22 of 24 with llama.cpp. At 12 workers, two of the six llama.cpp processes had median times of 283.32 and 163.55 ms. All observations enter the published medians. The best-budget comparison above uses four workers for both implementations. [Timing protocol](drivers/campaign.py)

## Workload and timing boundaries

* The model has width 768, FFN width 512, eight experts with top-four routing, 12 attention heads, two KV heads, a 4,096-token vocabulary and 64 context positions. The Go fixture generator uses seed 21. Q4_K encodes 29 source tensors, including the stacked experts. The other 14 tensors are F32. For llama.cpp the fixture builder adds the tokenizer mode `none` and the vocabulary size. Both files have the same tensor descriptors and the same 38,808,576 payload bytes. [Fixture generator](drivers/fixture.go.txt) · [Per-tensor hashes and geometry](fixture.json)
* At position `i` every engine receives ID `(3 + 53*i) % 4096`. Each pass starts with an empty KV cache and requests the complete vocabulary-logit row at every position. Go measures the public `DecodeStep` call. C++ times creation of the single-token batch entry, `llama_process`, and `llama_get_logits_ith` to synchronize its result. Both copy or hash the returned row outside the timer. File loading, tokenizer work, packing, process startup and KV-cache initialization are outside the measured interval. [Go driver](drivers/decode.go.txt) · [C++ driver](drivers/decode.cpp)
* The machine was a 32 GiB M2 Pro on macOS 27.0.1. Both Go binaries used Go 1.27.5 darwin/arm64, cgo, `GOEXPERIMENT=simd`, and the `blas q8k` build tags. `GOMAXPROCS` and `VECLIB_MAXIMUM_THREADS` matched the worker budget. Both selected `backend.CPUQ8K`. After a full warm pass, each Go process checked all 113 prepared matrix handles and 26,824,704 bytes of packed weights. llama.cpp used the official macOS-arm64 archive, CPU repacking, the same thread budget for ordinary and batch evaluation, and F32 K/V with offload disabled. Its runtime padded the requested context capacity of 64 to 256 cache cells. All 64 input positions were identical. [Residency and output checks by worker](quality.json) · [Official llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13132)
* The campaign pinned b13132 at 23:07:50 UTC on December 9, 2026. For each of four worker budgets, six rounds exercised all six process orders of prior GoAI, updated GoAI and llama.cpp. Each of the 72 fresh timing processes ran one complete warm pass and three timed passes. The table uses the median of the six process medians, and throughput is 64 divided by that time in seconds. Twelve separate processes captured full logits for accuracy and residency checks. [Release pin](release-pin.json) · [All 216 timing samples](timings.json)

## Numerical controls

Prior and updated GoAI produced bit-identical F32 logits for all 262,144 values at every worker count. The paired quality processes gave the same GoAI SHA-256 at every budget, and a distinct, worker-stable llama.cpp digest. The timing driver checked every GoAI pass against the expected digest; the C++ driver checked each of its timed outputs against its own warm output with a byte comparison. Fixed input IDs keep later positions comparable even when argmax decisions differ.

The FP64 control uses the same quantized model after expanding its weights to F32. An independent Go decoder checked **46,399,488 weight values** against the official ggml expansion, with zero differing bit patterns. The reference then evaluates the public floating-point Mixtral model in F64 with Accelerate and retains the F64 logits. Both compressed implementations agree with its top token at **57 of 64** positions. Mean top-five overlap was **93.75%** for GoAI and **93.44%** for llama.cpp. Mean KL divergence from the reference distribution was **0.0004363** and **0.0004746**, respectively. These are numerical checks on the synthetic inputs. [Per-position checks](quality.json) · [FP64 control](drivers/oracle.go.txt) · [Independent weight check](drivers/check_weights.go.txt)

A second run using the published reproduction script rebuilt the fixture and all three decoders from the pinned sources. At four workers it measured 23.979 ms for prior GoAI, 21.046 ms for updated GoAI and 21.224 ms for llama.cpp. Four workers again gave the fastest updated GoAI and C++ medians. The margin between them was 0.85% in this run. [Independent rebuild samples](rebuild-check.csv)

## Reproduction

From this directory, Python 3 can recompute the table and validate the captured quality and packing records using only the tracked files.

```sh
python3 verify.py
```

To reproduce this recorded comparison, use a checkout of [the baseline](https://github.com/jxsl13/goai/commit/fa107170bd48f3832f561972967a0e3eb0592299) and one containing [the measured implementation](https://github.com/jxsl13/goai/commit/8a41ad1bb83a6985c681766a0ffa18677d2ce3bd). On macOS arm64 with Go 1.27.5, Python 3.12+ and Apple clang, pass both paths and a new output directory.

```sh
python3 reproduce.py /path/to/previous-goai /path/to/updated-goai /path/to/new-results
```

The script generates both GGUF files locally and checks their full-file and tensor hashes. It retrieves the pinned official llama.cpp binary archive and headers and checks their digests. Pass `--release DIR` to use an existing directory containing the pinned archive, its extracted `llama-b13132` directory and the matching `include` directory. Add `--fp64` to generate the dequantized control and independently compare all reference logits. The default rerun needs only the quantized fixture and the public inference runtimes. [Reproduction script](reproduce.py)

For a new comparison, resolve the current Go and llama.cpp releases and record the revisions and artifact hashes with the new results.
