# TinyLlama CPU decoding with shared tokens and float32 KV

Both runtimes load the same TinyLlama 1.1B Q4_K_M weights, decode the same token IDs at the same positions, and return a host float32 vocabulary vector after each forward call. Each timed sample covers 16 teacher-forced single-token calls. The prefix is prepared before timing. A higher token rate is faster.

| Host | Workers | Prefix | GoAI tokens/s | llama.cpp tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 8.37 | 50.03 |
| Apple M2 Pro | 1 | 16 | 8.33 | 49.32 |
| Apple M2 Pro | 8 | 0 | 43.83 | 144.79 |
| Apple M2 Pro | 8 | 16 | 45.10 | 144.47 |
| Apple M2 Pro | 12 | 0 | 39.23 | 134.53 |
| Apple M2 Pro | 12 | 16 | 40.77 | 134.08 |
| AMD EPYC 7763 64-Core Processor | 1 | 0 | 1.62 | 20.32 |
| AMD EPYC 7763 64-Core Processor | 1 | 16 | 1.62 | 20.27 |
| AMD EPYC 7763 64-Core Processor | 4 | 0 | 4.17 | 47.61 |
| AMD EPYC 7763 64-Core Processor | 4 | 16 | 4.14 | 47.19 |
| Neoverse-N2 | 1 | 0 | 3.19 | 14.67 |
| Neoverse-N2 | 1 | 16 | 3.19 | 14.57 |
| Neoverse-N2 | 4 | 0 | 11.94 | 50.59 |
| Neoverse-N2 | 4 | 16 | 11.85 | 50.29 |

llama.cpp led each measured worker count and prefix on the release CPU backend. Its CPU kernels can repack K-quant weights and quantize activations. GoAI's ordinary CPU path consumes float32 activations. The timed boundaries include those runtime choices.

## Output agreement

Each process also returns all 32,000 logits at each of 32 consecutive positions of one prompt. The counts below are the lowest agreement across all retained worker settings and campaigns for each host. Each runtime had finite logits throughout.

| Host | Matching top tokens, out of 32 | Minimum position cosine |
| --- | ---: | ---: |
| Apple M2 Pro | 32 | 0.9935235 |
| AMD EPYC 7763 64-Core Processor | 32 | 0.9935944 |
| Neoverse-N2 | 31 | 0.9933074 |

## Reproduction

- Go 1.27.4, cgo, `GOEXPERIMENT=simd`, GoAI library revision `4571269f`, workers `e44e3194` and llama.cpp v1.1.0, b12774, source `171527522610996f5f0acf12334e185156ca8f44`. The comparison driver records the measured GGUF SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. [Model file](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/blob/52e7645ba7c309695bec7ac98f4f005b139cf465/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12774)
- M2 Pro ran macOS 27.0.1 with 32 GiB. GitHub-hosted Linux workers used four logical CPUs. [Linux benchmark run](https://github.com/jxsl13/goai/actions/runs/47184596769) · [x86-64 environment](amd64.txt) · [Arm64 environment](arm64.txt)
- The llama.cpp worker uses a 2,048-token context, one sequence, no GPU layers, no KV or operator offload, and float32 K and V. Both Go and the C++ intra-op pool use the listed worker limit. GoAI uses `QuantLlama.DecodeStep` with its ordinary growing CPU cache. llama.cpp clears a preallocated cache. Both exclude loading, model preparation and process-local warmup from timed samples.
- Four fresh-process campaigns alternate the engine order. Each process runs one untimed sample and three measured samples per prefix. The reported rate is 16 divided by the median of campaign-median durations in seconds. [All 336 observations](samples.csv) · [Summary](summary.csv) · [Prompt token IDs](tokens.txt)
- The workflow contains the exact release downloads, checksums, build commands and benchmark invocation. On macOS, compile the same C++ source against the b12774 arm64 shared libraries. [Reproduction workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml) · [Driver](../../../../../testdata/quant_cpu_decode/compare.py)
