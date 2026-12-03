# Prepared CPU weights and Q8_K activations

GoAI's opt-in CPUQ8K backend rounds each single-token activation block to eight bits and packs groups of four Q4_K or Q6_K output rows. The same test binary can select ordinary CPU or CPUQ8K. Each run uses identical TinyLlama 1.1B Q4_K_M weights, input positions, float32 K/V and synchronized host logits. Higher token rates are faster.

| Host | Workers | Prefix | Ordinary GoAI tokens/s | GoAI CPUQ8K tokens/s | llama.cpp tokens/s | CPUQ8K wins in six campaigns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 0 | 8.39 | 52.71 | 50.48 | 6 |
| Apple M2 Pro | 1 | 16 | 8.39 | 51.78 | 50.01 | 6 |
| Apple M2 Pro | 8 | 0 | 43.51 | 76.25 | 144.77 | 0 |
| Apple M2 Pro | 8 | 16 | 44.59 | 73.36 | 144.27 | 0 |
| Apple M2 Pro | 12 | 0 | 39.16 | 75.97 | 128.56 | 0 |
| Apple M2 Pro | 12 | 16 | 40.11 | 73.58 | 124.77 | 0 |
| AMD EPYC 9V74 80-Core Processor | 1 | 0 | 0.96 | 20.14 | 32.25 | 0 |
| AMD EPYC 9V74 80-Core Processor | 1 | 16 | 0.94 | 20.09 | 31.82 | 0 |
| AMD EPYC 9V74 80-Core Processor | 4 | 0 | 4.13 | 32.40 | 48.99 | 0 |
| AMD EPYC 9V74 80-Core Processor | 4 | 16 | 4.18 | 31.55 | 49.28 | 0 |
| Neoverse-V3 | 1 | 0 | 3.15 | 19.18 | 16.57 | 6 |
| Neoverse-V3 | 1 | 16 | 3.15 | 18.92 | 16.40 | 6 |
| Neoverse-V3 | 4 | 0 | 12.00 | 45.35 | 55.06 | 0 |
| Neoverse-V3 | 4 | 16 | 11.92 | 44.24 | 55.66 | 0 |

CPUQ8K led llama.cpp in all six one-worker campaigns on Apple M2 Pro and Neoverse-V3 at both prefix lengths. On AMD EPYC 9V74 it raised the empty-cache one-worker rate from 0.96 to 20.14 tokens/s. llama.cpp reached 32.25. At the higher worker counts llama.cpp led on all three hosts.

## Agreement and memory

Four prompts cover English prose, arithmetic, Python code and German text. The workers compare all vocabulary logits at each of the first 32 teacher-forced positions. The table gives CPUQ8K's worst per-prompt result against llama.cpp on each host. These observations describe this checkpoint and these inputs. The CSV includes the individual prompt scores and ordinary CPU results. [Per-prompt agreement](quality.csv)

| Host | Lowest top-token agreement, out of 32 | Lowest position cosine |
| --- | ---: | ---: |
| Apple M2 Pro | 30 | 0.9977933 |
| AMD EPYC 9V74 80-Core Processor | 30 | 0.9973854 |
| Neoverse-V3 | 29 | 0.9973995 |

The median whole-process peak footprint on M2 Pro with eight workers was 1.26 GiB for ordinary GoAI, 2.01 GiB for CPUQ8K and 0.73 GiB for llama.cpp. Each measurement starts a fresh process and includes loading and preparing the model. The extra Go weight layout occupies 592 bytes per four Q4_K blocks and 1,096 bytes per four Q6_K blocks. The handle can reconstruct the exact original GGUF layout from its snapshot when a fallback operation needs it. [Peak memory samples](memory.csv)

## Reproduction

- Go 1.27.4 with cgo, `GOEXPERIMENT=simd`, `-tags q8k`, source `a9d08dc2ca4cf977d83e6d8770b5c8888c56bf3e`. llama.cpp v1.1.0 b12774 uses the official release libraries and the matching public headers. The shared model SHA-256 is `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. [Pinned model](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/blob/52e7645ba7c309695bec7ac98f4f005b139cf465/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12774)
- Six fresh-process campaigns rotate and reverse the three engines. Each worker warms the model, prepares the specified prefix outside timing, and records three samples of 16 sequential forward calls. Rates are 16 divided by the median of campaign-median durations in seconds. The extra prompts run independently for output verification.
- M2 Pro ran macOS 27.0.1 with 32 GiB. The Linux hosts expose four logical CPUs. [Native CI and benchmark](https://github.com/jxsl13/goai/actions/runs/47189878735) · [Linux x86-64 environment](amd64.txt) · [Linux Arm environment](arm64.txt)
- The workflow verifies the downloaded files and gives the exact build and benchmark commands. On macOS, compile the same C++ worker against the b12774 macOS libraries and select 1, 8 and 12 workers. [Workflow](../../../../../.github/workflows/bench-quant-cpu-decode.yml) · [Comparison driver](../../../../../testdata/quant_cpu_decode/compare.py) · [All 756 timing observations](samples.csv) · [Summary](summary.csv)
