# Benchmarks — GoAI vs the incumbents

> **In plain terms:** this page answers one question — *how fast is GoAI
> compared to the software people actually use today?* Every table pits GoAI
> against an industry-standard incumbent (llama.cpp, vLLM, PyTorch, NumPy,
> scikit-learn) on the **same machine, same data, same model weights**, and
> reports wins and losses with equal prominence. Numbers are point-in-time
> measurements on the named hardware and date; the authoritative, running log —
> with full methodology, variance and history — is
> [`docs/benchmarking.md`](docs/benchmarking.md).

**How to read the terms** (each explained once, here): **tok/s** = generated
tokens per second (higher is better). **GFLOP/s** = billions of floating-point
operations per second (higher is better). **GEMM** = general matrix multiply,
the core operation of deep learning. **Decode** = generating one token at a
time from a language model; **prefill** = processing the whole prompt in one
batch before decoding starts. **KV cache** = the attention key/value memory a
model keeps per generated token. **Quantization** = storing weights in fewer
bits (Q8_0 ≈ 8 bits, Q4_K ≈ 4.5 bits per weight) to cut memory and bandwidth.
**GGUF** = llama.cpp's single-file model format. **BLAS** = the decades-old
optimized linear-algebra libraries (Accelerate, OpenBLAS) behind NumPy/PyTorch.
**GQA** = grouped-query attention (several query heads share one key/value
head). **SIMD** = the CPU's vector math unit; **AMX** = Apple's matrix
coprocessor; **MPS** = Metal Performance Shaders, Apple's GPU compute library.

Two machines appear below:

- **M2 Pro** — Apple M2 Pro (darwin/arm64), macOS, Go 1.26; Python side
  numpy 2.5.1, torch 2.12.1 in the repo `.venv`.
- **RTX 3060** — NVIDIA GeForce RTX 3060 12 GB on a Linux/amd64 host (Zen 3
  CPU); GoAI's `-tags cuda` backend vs llama.cpp (prebuilt Vulkan,
  b9960–b10012) and vLLM 0.25.1 (torch 2.11+cu130).

---

## CPU decoding with prepared K-quant weights

On December 11, 2026, importing GoAI with Go 1.27.5 cgo on an M2 Pro made the tuned CPU path available to ordinary `QuantLlama.Generate` without build tags or a preference change. TinyLlama Q4_K_M measured about **100 tok/s** for 32 generated tokens after a 128-token prompt, up from **16 tok/s** in the preceding default build. The eight-worker results below use medians of three warm GoAI requests. The latest llama.cpp nightly runs CPU-only with eight threads and four repetitions. GoAI includes greedy sampling, and its prefill figure includes the first output projection. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

| Prompt tokens | GoAI prefill tok/s | llama.cpp prefill tok/s | GoAI decode tok/s | llama.cpp decode tok/s |
|---:|---:|---:|---:|---:|
| 128 | 520 | 708 | 100 | 145 |
| 512 | 538 | 669 | 83 | 124 |
| 1,024 | 502 | 627 | 80 | 89 |

Append-only NEON attention in the ordinary arm64 build improved TinyLlama Q4_K_M greedy decode at all three tested prefix depths. The M2 Pro comparison used eight workers, 32 generated tokens, and alternating binary order with eight warm measurements per build and depth. Timing starts at the first prompt logit, and generation uses the plain `nlp.Greedy()` sampler. All 17,408,000 vocabulary logits across 544 trained-model decode steps were bit-identical. Separate tests covered sliding windows, nonfinite rows, and cache reset.

| Prompt tokens | Previous decode tok/s | Append-only NEON decode tok/s |
|---:|---:|---:|
| 128 | 99 | 114 |
| 512 | 85 | 101 |
| 1,024 | 74 | 89 |

Packing half-precision weight panels in AMX store order removed the intermediate output tile and its NEON rearrangement. On the M2 Pro, the change improved 128-token TinyLlama Q4_K_M prefill by **3.5%** at the median of 20 paired runs, using eight workers, float32 KV, and Go 1.27.5. Median throughput was 633 tok/s before and 637 tok/s after. The paired ratio accounts for variation between rounds. The run measured llama.cpp b13171 at 678 tok/s with eight CPU threads and float32 KV. Across 128-, 512-, and 1,024-token prompts, all 3,168,000 vocabulary logits checked were bit-identical. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

Sharing NEON key and value loads between two query heads reduced isolated 128-key attention latency from **35.9 µs to 31.9 µs** on the M2 Pro, with 32 query heads, four KV heads, and 64 features per head. In 12 paired TinyLlama Q4_K_M runs at each depth, the median paired decode gain was **2.6%** after 128 prompt tokens and **1.2%** after 512. The 128-token medians were 112 and 116 tok/s, and llama.cpp b13171 measured 141 tok/s with eight CPU threads and float32 KV. All 17,408,000 logits checked across 544 fixed-input decode steps were bit-identical. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

Grouping eligible QKV and feed-forward AMX projections now shares packed activations and one parallel dispatch. On M2 Pro, eight paired TinyLlama Q4_K_M runs at each depth measured median paired prefill gains of **4.8% at 128 tokens** and **9.5% at 512**. The 128-token medians were 686 and 716 tok/s, and the 512-token medians were 606 and 649 tok/s. Current llama.cpp b13171 measured 700 and 666 tok/s with eight CPU threads and float32 KV. Longer prompts continue using independent projections. All 3,168,000 checked trained-model logits matched bit for bit. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

A follow-up on the grouped AMX merge used six pairs of fresh processes, alternating GoAI and llama.cpp run order on the M2 Pro. At a 128-token prefix with eight CPU workers and float32 KV, median prefill was **625 tok/s for GoAI and 717 tok/s for llama.cpp b13171**. Median throughput over 32 generated tokens was **105 and 141 tok/s**. GoAI used its ordinary greedy sampler, and model loading and the first request were outside its warm measurements. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

A second six-pair run measured **632 and 719 tok/s for prefill** and **108 and 142 tok/s for decode**. The GoAI probe uses fixed valid token IDs, while llama-bench supplies its own tokens. Run `python3 testdata/quant_cpu_decode/generate_compare.py MODEL.gguf /path/to/llama-bench --reference-build 13171` with the same TinyLlama Q4_K_M weights. [Comparison runner](testdata/quant_cpu_decode/generate_compare.py) · [Second run samples](internal/benchcompare/leadership/evidence/tinyllama-cpu-generation-20261212/samples.json)

The default macOS arm64 CPU backend uses Go assembly for SwiGLU batches of at least 512 rows, including the path used by CPUQ8K. Twelve alternating TinyLlama Q4_K_M pairs at a 512-token prefix measured a **4.2% median paired prefill gain** and a **3.4% reduction in total request time** including 32 decode steps. Fresh-process measurements varied more, especially at 128 tokens, so the optimized path starts at 512 rows. The scalar and NEON paths produced identical bits for all 3,168,000 checked trained-model logits at prompt lengths of 128, 512 and 1024.

Reusing the private residual buffer in eager CPUQ8K decode cut allocations from **3.03 MB to 2.66 MB per token (12.2%)** for TinyLlama Q4_K_M on M2 Pro, measured over 64 decode steps after a 128-token prompt. All 3,168,000 checked model logits matched bit for bit. Fresh-process pairs with 128- and 512-token prompts showed no consistent single-stream decode throughput change. With eight CPU workers, six paired trials at each concurrency measured median aggregate generation throughput gains of **5.7% at two streams** and **4.7% at four streams**, including prefill at 128 prompt tokens and 48 generated tokens per stream.

Extending residual reuse to prefill and sharing one RMSNorm destination cut prefill allocations from **354 MB to 262 MB at 128 tokens** and **1.48 GB to 1.11 GB at 512 tokens**. Decode allocations fell from **2.66 MB to 2.29 MB per token**. At 512 prompt tokens and 64 decode steps, eight pairs each sharing a fresh process measured **8.1% lower median paired request time**. The repeated same-process campaign was within 1% at 512 tokens. Four-stream aggregate throughput stayed within 1% at both prompt lengths while total allocation per generated token fell 23–24%, including prefill. These TinyLlama Q4_K_M trials ran on M2 Pro with eight CPU workers, and all 3,168,000 checked model logits matched bit for bit.

The default ARM64 FP32 attention path shares key and value loads across query-head pairs for prompts of at least 512 rows with an even number of query heads per KV head. At a 512-token prefix on M2 Pro, the isolated attention kernel took **19% less time**, and eight paired TinyLlama Q4_K_M trials measured **3.6% higher median prefill throughput**. Rotating CPUQ8K's private query and key buffers in place saved another **26 MB of allocation at 128 prompt tokens**, **105 MB at 512**, and **0.21 MB per decoded token**. All 3,168,000 checked model logits matched bit for bit.

Single-row SwiGLU on macOS arm64 uses the same exact NEON kernel as long prompt batches. An isolated 5,632-element row took **9.9 µs versus 35.6 µs** on M2 Pro. Twelve alternating TinyLlama Q4_K_M pairs at each depth measured median paired decode throughput gains of **2.5% after a 128-token prompt** and **8.4% after a 512-token prompt**. All 3,168,000 checked model logits matched bit for bit.

Packing weights across all columns of an AMX feature band before starting the next one reduced isolated 5,632-feature panel packing time by **40% for Q4_K** and **32% for Q6_K** on M2 Pro. Eight physical-M2 TinyLlama Q4_K_M pairs verified AMX execution and measured **4.7% higher median paired prefill throughput at 512 tokens**. Prefill at 128 tokens was 6.0% slower, so feature bands now start at 512 prompt rows. This supersedes end-to-end timings taken in a sandbox where AMX capability reads failed. The reordered panels matched bit for bit.

Use `--require-amx` with the CPU comparison runner to verify at least one successful FP16 AMX product in every GoAI request. The benchmark process needs access to `machdep.cpu.brand_string` and `kern.hv_vmm_present` on a physical M2. Use `--prefix 512 --decode-steps 64` for the longer prompt campaign.

ARM64 attention scales finite scores and selects the softmax peak in one NEON pass. An isolated 512-score row took **0.11 µs versus 0.62 µs** on the physical M2 Pro. Twelve alternating TinyLlama Q4_K_M pairs using the paired-head path measured median decode throughput gains of **3.6% after 128 prompt tokens** and **3.5% after 512**. Eight pairs at each depth sharing fresh processes measured decode changes within 1% with the shared pass. All 3,168,000 checked model logits matched bit for bit.

Per-sequence CPUQ8K projection destinations reduced decode allocations from **2.08 MB to 0.38 MB per token** for TinyLlama Q4_K_M on the physical M2 Pro. Eight fresh-process pairs at each depth measured **4.8% higher median paired decode throughput after 512 prompt tokens** and a change within 1% after 128. All 3,168,000 checked model logits matched bit for bit.

Reusing the private `Generate` logits destination and the decoder's normalization row reduced allocation further to **0.24 MB per token**. TinyLlama Q4_K_M on the physical M2 Pro showed median paired decode gains of **1.9% in repeated requests** and **5.5% in fresh-process pairs** after a 128-token prompt. At 512 tokens, the repeated requests were within 1% and the fresh-process pairs measured a 2.6% decline. The model logits matched bit for bit.

On a 32 GiB M2 Pro, the public CPUQ8K decoder evaluated 64 fixed input tokens on a four-layer Q4_K Mixtral fixture in **20.96 ms (3,053 tokens/s)**. Prior GoAI took 23.77 ms and llama.cpp b13132 took 21.48 ms (2,980 tokens/s) at the same four-worker budget, the fastest tested setting for both updated GoAI and llama.cpp. The comparison used 72 fresh CPU processes across 1, 4, 8 and 12 workers. Rebuilding the fixture and decoders reproduced the ordering at four workers with medians of 21.05 ms for GoAI and 21.22 ms for llama.cpp.

GoAI preserved every vocabulary logit bit across the update. GoAI and llama.cpp each matched the FP64 control’s top token at 57 of the 64 positions. [Per-budget results, output checks and reproducible drivers](internal/benchcompare/leadership/evidence/m2-quant-mixtral-cpuq8k-20261210/README.md)

At 1,024 cached tokens with eight M2 Pro workers, parking idle projection helpers raised ordinary CPU attention decode throughput from 74.84 to 89.77 tokens/s. Process CPU time fell from 71.39 to 53.47 ms/token. The complete vocabulary outputs were byte-identical. [Long caches, concurrent requests, CPU time and llama.cpp controls](internal/benchcompare/leadership/evidence/cpu-projection-polling-20261204/README.md)

The preceding activation-buffer revision led llama.cpp in all ten M2 Pro TinyLlama Q4_K_M workload medians across one, two, four, eight and twelve workers (60 of 60 paired campaigns). In a separate 24-campaign run with eight workers after a 16-token prefix, GoAI reached 146.60 tokens/s and llama.cpp 144.41. GoAI led all 24 paired campaigns. GoAI also led all four workload medians on both Neoverse-N2 and Xeon 6975P-C. [Trained decoding, spread, CPU time and allocation measurements](internal/benchcompare/leadership/evidence/tinyllama-cpu-activation-20261204/README.md)

Grouped-query CPU attention on M2 Pro with eight workers and 32 cached keys took 13.33 µs, compared with 20.23 µs previously, 15.05 µs for NumPy and 37.71 µs for PyTorch. The ordinary Go build handled a single cached key in 2.03 µs with one worker, down from 4.39 µs. [All 26 SIMD shapes, six portable single-key shapes and output checks](internal/benchcompare/leadership/evidence/cpu-grouped-decode-20261204/README.md)

At a 1,024-token prefix on M2 Pro, routing grouped attention to the optional BLAS backend raised TinyLlama CPUQ8K throughput from 70.81 to 94.30 tokens/s with eight workers, and from 30.71 to 45.62 with one worker. Maximum observed logit difference was zero across the tested hosts and prompts. [Matched long-cache decoding, public operators and Linux threading modes](internal/benchcompare/leadership/evidence/blas-grouped-decode-20261204/README.md)

On December 4, append-only TinyLlama CPU decoding at a 1,024-token prefix reached 107.07 tokens/s on eight M2 Pro workers. Ordinary BLAS GoAI reached 99.63 and llama.cpp v1.1.1 reached 104.48. A second eight-order run with all runtime changes measured 107.53 tokens/s for append-only Go and 105.15 for llama.cpp. The two Go paths returned byte-identical vocabulary logits. The prepared decoder retains an additional widened KV history. [Worker counts, C++ comparisons, quality and memory](internal/benchcompare/leadership/evidence/cpu-cache-handoff-20261204/README.md)

The preceding compact-weight revision decoded TinyLlama Q4_K_M at 148.18 tokens/s from an empty cache with eight M2 Pro workers. The previous build reached 139.43 and llama.cpp reached 141.68. After a 16-token prefix GoAI reached 138.81 and llama.cpp 144.49. GoAI led nine of ten M2 Pro workload medians and all four on Neoverse-N2. On AMD EPYC 9V74, one-worker throughput rose from 21.44 to 30.81 tokens/s, compared with llama.cpp at 31.13. The new layout saved 44.375 MiB in prepared TinyLlama weights. [Compact weight comparison, memory and accuracy](internal/benchcompare/leadership/evidence/tinyllama-cpu-compact-q6-20261204/README.md)

The preceding worker scheduling change improved four-worker M2 Pro throughput from 70.85 to 139.59 tokens/s in its matched campaign. [Single and concurrent request measurements](internal/benchcompare/leadership/evidence/tinyllama-cpu-workers-20261203/README.md)

The earlier vectorization of Q8_K activation conversion improved single-worker M2 Pro throughput from 52.59 to 56.72 tokens/s in its matched campaign. [Activation conversion comparison](internal/benchcompare/leadership/evidence/tinyllama-cpu-vector-q8k-20261203/README.md)

CPUQ8K rounds activations to eight bits and prepares groups of four weight rows. In the initial M2 Pro memory campaign, the prepared backend used 2.01 GiB of peak process memory and ordinary CPU used 1.26 GiB. Against llama.cpp, CPUQ8K matched 30 to 32 top tokens per 32-position prompt across four inputs on M2 Pro. [Ordinary CPU comparisons, accuracy and memory measurements](internal/benchcompare/leadership/evidence/tinyllama-cpu-q8k-20261203/README.md)

## Direct BF16 CPU decoding

On M2 Pro with eight workers, TinyLlama 1.1B with exact BF16 GGUF weights took 46.22 ms for a two-token forward and 67.41 ms for four tokens. The previous builds took 174.66 ms and 189.97 ms in the respective paired campaigns. PyTorch 2.15 CPU took 230.07 ms and 231.59 ms. The GoAI logits matched exactly. On Neoverse N2, the same kernels improved all 24 operator configurations by 1.94–2.72× with identical output hashes. [M2 conditions and Linux artifacts](https://github.com/jxsl13/goai/pull/1371)

On two Xeon 6975P-C runners, grouped resident BF16 Q/K/V and SwiGLU projections reduced SmolLM2-135M-Instruct one-token forward latency from 16.52–17.72 ms to 13.18–14.13 ms across six prompt and runner pairs. PyTorch 2.15 CPU took 26.84–28.25 ms. All GoAI logits matched exactly at one, two, four, and eight tokens. This path uses Go SIMD on amd64. [Paired trained-model results](https://github.com/jxsl13/goai/actions/runs/47592907298)

Grouping the same resident projections also improved SmolLM2-135M-Instruct
forwards on two Xeon 6975P-C runners with Go SIMD and four workers. Across
six prompt and runner pairs per length, 16-token forwards went from
38.79–41.45 ms to 35.67–38.28 ms, 24-token forwards from 46.18–49.87 ms to
42.24–46.20 ms, and 32-token forwards from 57.83–64.24 ms to 53.85–59.29 ms.
GoAI led the qualified llama.cpp comparison in every paired case and
returned bit-identical logits to the ungrouped build.
[Paired model comparisons](https://github.com/jxsl13/goai/actions/runs/47625921865)

With four Linux amd64 workers, short full-width polling accelerates single-row
resident BF16 projections. On EPYC 7763, SmolLM2 one-token forwards improved
from 11.47–11.76 ms to 8.51–8.99 ms across three prompts. The fastest qualified
llama.cpp modes took 9.28–9.55 ms. In the scheduling trial on Xeon 6975P-C,
GoAI improved from 12.95–13.10 ms to 10.44–11.17 ms and qualified llama.cpp
modes took 9.68–10.22 ms. Both Go revisions returned bit-identical vocabulary
logits at one, two, four, and eight tokens.
[Default scheduling](https://github.com/jxsl13/goai/actions/runs/47614081125)
[Initial Linux trials](https://github.com/jxsl13/goai/actions/runs/47613372775)

With that four-worker Linux policy, skipping the provably finite query and
key projections further reduces a stateless one-token forward. On Xeon
6975P-C, SmolLM2 took 9.16–9.53 ms, compared with 10.54–11.04 ms with polling
alone and 9.20–10.05 ms for qualified llama.cpp modes. GoAI led on two of
three prompts. On EPYC 9V74 it led on all three, at 7.65–7.75 ms versus
8.74–8.78 ms. All GoAI logits matched exactly.
[Matched native results](https://github.com/jxsl13/goai/actions/runs/47614506395)

For two-token prompts on four Linux amd64 workers, the scoped short polling
policy reduced SmolLM2 latency from 19.25–19.32 ms to 14.77–15.43 ms on Xeon
6975P-C and from 11.32–11.38 ms to 6.93–7.04 ms on EPYC 9V45. Eight-token
latency improved on both hosts. Four-row products use the original scheduling
policy, which ran faster on Xeon in the broader trial. GoAI logits matched
exactly. In that earlier comparison, qualified llama.cpp took 16.17–16.64 ms
on Xeon and 8.86–9.06 ms on EPYC for two-token prompts.
[Scoped comparison](https://github.com/jxsl13/goai/actions/runs/47616739797)
[Paired comparisons with llama.cpp](https://github.com/jxsl13/goai/actions/runs/47614995756)

An AVX-512 kernel reuses each packed weight tile across all eight prompt rows.
On two Xeon 6975P-C runners, this reduced eight-token SmolLM2 latency from
28.39–29.65 ms to 27.12–28.72 ms across six prompt and runner pairs. GoAI
returned bit-identical vocabulary logits. Qualified llama.cpp medians were
25.85–28.63 ms in the same campaigns.
[Native comparisons and exact kernel tests](https://github.com/jxsl13/goai/actions/runs/47616129516)

An AVX-512 broadcast kernel reuses each packed weight tile across sixteen
rows. SmolLM2 took 40.38–42.73 ms on Xeon Platinum 8573C, down from
50.89–52.26 ms, compared with 48.64–53.06 ms for qualified llama.cpp.
On Xeon 6975P-C, GoAI improved from 42.51–43.93 ms to 39.02–39.65 ms.
Every compared GoAI logit matched bit for bit.
[Native comparisons and exact kernel tests](https://github.com/jxsl13/goai/actions/runs/47618314066)

The AVX-512 broadcast path also reuses each packed weight tile across
24 rows. SmolLM2 took 47.13–48.92 ms on Xeon 6975P-C, down from
56.26–58.33 ms, and 46.76–47.62 ms on EPYC 9V74, down from 61.80–62.48 ms.
GoAI led the qualified llama.cpp medians on both hosts and matched all
vocabulary logits from the previous GoAI build.
[Xeon comparison](https://github.com/jxsl13/goai/actions/runs/47619950359)
[EPYC comparison](https://github.com/jxsl13/goai/actions/runs/47621106487)

For 32-token prompts, two direct sixteen-row AVX-512 products reduced
SmolLM2 latency from 47.37–48.45 ms to 38.84–39.69 ms on EPYC 9V45 and
from 79.32–84.30 ms to 60.63–66.92 ms on Xeon Platinum 8573C. On the Xeon
runner, GoAI led both qualified llama.cpp cases. The GoAI logits matched
bit for bit at 32 and 64 tokens.
[Native comparisons](https://github.com/jxsl13/goai/actions/runs/47623381929)

For 64-token prompts, two 24-row products and one sixteen-row product
reduced SmolLM2 latency on Xeon 6975P-C from 116.72–127.20 ms to
101.23–106.41 ms, compared with 115.63–116.05 ms for qualified llama.cpp.
On Xeon 6973P-C, latency fell from 126.03–136.10 ms to 106.80–120.08 ms,
compared with 122.34–125.44 ms for qualified llama.cpp. GoAI logits
matched bit for bit. PyTorch CPU led the 64-token comparisons on both
hosts.
[6975P-C comparison](https://github.com/jxsl13/goai/actions/runs/47624083395)
[6973P-C comparison](https://github.com/jxsl13/goai/actions/runs/47625281379)

The default amd64 build also decodes one BF16 activation row directly, without requiring the Go SIMD experiment. SmolLM2 took 33.97–36.01 ms on EPYC 7763 and 19.55–21.24 ms on EPYC 9V45, down from 98.92–104.52 ms and 56.12–58.75 ms. Both GoAI revisions returned exact matching logits at one, four, and eight tokens. PyTorch 2.15 CPU led the four- and eight-token controls on both hosts. [Native amd64 operator and model results](https://github.com/jxsl13/goai/actions/runs/47595505943)

For raw BF16 weights in the ordinary Linux Go build, the Intel AVX-512
gather kernel reduced one-token SmolLM2 latency on Xeon 6975P-C from
30.39–30.98 ms to 24.15–24.91 ms with bit-identical vocabulary logits.
The kernel uses canonical weights directly, with no resident packed copy.
[Paired default-build measurements](https://github.com/jxsl13/goai/actions/runs/47626298585)

On Xeon 6975P-C, sharing raw BF16 weight gathers across input rows in
the ordinary Go build reduced SmolLM2 latency from 50.55–52.67 ms to
24.27–25.32 ms at two tokens, from 80.80–90.17 ms to 29.12–29.98 ms at
four, and from 155.38–167.85 ms to 50.18–51.39 ms at eight. The vocabulary
logits matched bit for bit. PyTorch CPU led the eight-token comparison,
and qualified llama.cpp modes led all three lengths. These gathers are
enabled on Linux Intel CPUs with AVX-512 BF16 support.
[Native comparisons and exact logit checks](https://github.com/jxsl13/goai/actions/runs/47627364240)

With the same shapes and compiler, fetching two adjacent BF16 weights per
gather brought the one-token range from 23.96–24.98 ms to 22.13–22.88 ms
and the eight-token range from 52.91–53.71 ms to 47.04–48.05 ms across two
Xeon 6975P-C runners. Two- and four-token prompts also improved on both
runners, with bit-identical vocabulary logits in every paired comparison.
[Paired adjacent-weight trial](https://github.com/jxsl13/goai/actions/runs/47628605170)

The ordinary Linux Intel build can also apply the raw gather kernel to
16-, 24-, and 32-token prompts. On Xeon 6975P-C, SmolLM2 took
89.79–90.69 ms at 16 tokens, 102.22–103.33 ms at 24, and 131.34–132.28 ms
at 32, down from 459.47–467.24 ms, 624.16–627.24 ms, and
817.47–817.80 ms, respectively. All logits matched bit for bit.
PyTorch CPU and qualified llama.cpp modes remained faster at these lengths.
[Native comparisons and exact logit checks](https://github.com/jxsl13/goai/actions/runs/47631950851)

Using sixteen activation rows per gather lowered exact 32-token
SmolLM2 latency on Xeon 6975P-C from 129.54–133.72 ms to
124.81–128.73 ms across two paired trials. All vocabulary logits
matched bit for bit.
[First tile trial](https://github.com/jxsl13/goai/actions/runs/47632907252)
[Independent repeat](https://github.com/jxsl13/goai/actions/runs/47633608905)

The raw paths also reuse their eight-row tiles at 48 and 64 tokens.
Across two Xeon 6975P-C runners, ordinary GoAI 64-token forwards went
from 1547–1579 ms to 245–252 ms. On Xeon Platinum 8370C, the AVX2
fallback took 402–408 ms, down from 2363–2372 ms. The 48-token cases
also improved on each host. Full vocabulary logits matched bit for bit
and both PyTorch CPU and qualified llama.cpp modes remained faster.
[Paired native benchmarks](https://github.com/jxsl13/goai/actions/runs/47634186365)

The ordinary Linux raw BF16 path now covers every prompt length through
64 tokens. At 63 tokens, SmolLM2 took 235–244 ms on EPYC 9V45 and
264–267 ms on two Xeon 6975P-C runners, down from 1180–1192 ms
and 1603–1615 ms respectively. The same builds improved all measured
3-, 7-, 17-, and 31-token cases. Full vocabulary logits matched bit for
bit. Qualified llama.cpp modes remained faster in this campaign.
[Native comparisons and exact tail checks](https://github.com/jxsl13/goai/actions/runs/47635506530)

The native raw BF16 path also covers prefill through 128 tokens.
In ordinary Go builds with four workers, paired SmolLM2 medians at
128 tokens fell from 2250.27 to 320.16 ms on EPYC 9V45, from 3966.11
to 958.82 ms on EPYC 7763, and from 1473.35 to 838.60 ms on Neoverse
N2. Every compared vocabulary logit matched bit for bit.
[Native comparisons](https://github.com/jxsl13/goai/actions/runs/47642127381)

At 256 tokens, the same exact native paths reduced SmolLM2 prefill
from 6363.33 ms to 1117.69 ms on Xeon 6975P-C and from 2852.17 ms
to 1587.23 ms on Neoverse V3. The four-worker Go builds returned
bit-identical vocabulary logits.
[Native comparisons](https://github.com/jxsl13/goai/actions/runs/47644859652)

Reusing bounded raw BF16 input scratch lowered allocated bytes per
32-token SmolLM2 forward from 75.55 MiB to 38.85 MiB on one Xeon
6975P-C runner and two EPYC 7763 runners. At eight tokens the
corresponding medians fell from 19.75 MiB to 9.87 MiB. Vocabulary
logits matched bit for bit. Matched Intel timings mostly changed
by less than 2%.
[Model allocation comparison](https://github.com/jxsl13/goai/actions/runs/47635921909)
[Matched timing comparison](https://github.com/jxsl13/goai/actions/runs/47634841173)

Using one gather for all eight activation rows lowered the eight-token
range from 47.96–48.98 ms to 41.75–42.72 ms on two Xeon 6975P-C runners,
with bit-identical logits. PyTorch CPU took 45.27–47.53 ms and led none
of the six pairs. Qualified llama.cpp configurations took 25.47–29.11 ms.
The four-token control stayed near 30 ms.
[Paired eight-row trial](https://github.com/jxsl13/goai/actions/runs/47629608734)

On Linux CPUs that use the AVX2/FMA fallback, transposing contiguous
raw BF16 loads sped up SmolLM2 with the ordinary Go toolchain and four
workers. On EPYC 7763, one token went from 34.20–35.52 ms to
30.58–31.33 ms and four from 92.40–96.71 ms to 46.43–46.78 ms.
On EPYC 9V45, one token went from 22.10–23.67 ms to 18.79–19.30 ms
and four from 75.24–78.12 ms to 32.55–33.30 ms. Vocabulary logits
matched bit for bit. GoAI led PyTorch CPU on one and four tokens on
both hosts, and llama.cpp led the qualified comparisons.
[Native comparisons and exact logit checks](https://github.com/jxsl13/goai/actions/runs/47631882513)

The AVX2 path also shares loads across two and eight activation rows.
On EPYC 9V45, SmolLM2 took 25.09–25.68 ms at two tokens, 36.48–37.14 ms
at eight, and 83.36–84.13 ms at sixteen, down from 43.50–45.17 ms,
133.94–144.01 ms, and 357.82–375.60 ms. On EPYC 7763 the same lengths took
34.31–34.98 ms, 67.39–68.38 ms, and 140.69–142.49 ms, down from
55.51–56.46 ms, 167.48–180.33 ms, and 578.52–599.60 ms. All output logits
matched bit for bit. PyTorch CPU led at sixteen tokens and at eight on
EPYC 7763. llama.cpp led the qualified comparisons.
[Native comparisons and exact output checks](https://github.com/jxsl13/goai/actions/runs/47632765226)

For eight-token SmolLM2 on two AVX-512-capable EPYC 9V45 runners,
contiguous eight-column tiles brought the AVX2 baseline from
36.29–38.01 ms down to 30.52–32.07 ms. Every GoAI logit matched
bit for bit. PyTorch CPU took 41.22–45.77 ms, and the qualified
llama.cpp modes took 14.54–15.79 ms.
[Native comparisons](https://github.com/jxsl13/goai/actions/runs/47634549910)

For longer prompts on those AMD AVX-512 paths, eight-column tiles
combine with the existing AVX2 row tails. At 64 tokens, paired SmolLM2
latency on EPYC 9V45 fell from 225–233 ms to 157–163 ms and on EPYC
9V74 from 367–370 ms to 259–262 ms. The 63-token cases improved on
both hosts, from 234–247 ms to 177–183 ms and from 376–381 ms to
283–290 ms respectively. All compared vocabulary logits matched bit
for bit. PyTorch CPU and qualified llama.cpp modes remained faster
at these lengths.
[Aligned prompts](https://github.com/jxsl13/goai/actions/runs/47640222370)
[Mixed-length prompts](https://github.com/jxsl13/goai/actions/runs/47641085840)

With the ordinary Go toolchain build and the optional `bf16resident` tag,
AVX-512 amd64 can keep compact packed weights and accumulate in F64.
Across two Xeon 6975P-C runners, SmolLM2 took 14.82–16.71 ms for one token
versus 30.25–31.14 ms with raw weights. Sixteen tokens took
61.96–63.30 ms versus 461.07–463.61 ms. The raw and resident vocabulary
logits matched bit for bit at one, four, eight, and sixteen tokens.
The resident mode keeps a compact packed copy of the weights.
[Native comparisons and exact tests](https://github.com/jxsl13/goai/actions/runs/47624461127)

On M2 Pro, the optional ARM64 resident modes used the same exact BF16 TinyLlama 1.1B checkpoint. Measurements use eight workers, Go 1.27.4, and the median first timed forward in eight counterbalanced campaigns, with one warm-up per prompt.

| Prompt tokens | Default GoAI, raw F64 | `-tags bf16resident`, packed F64 | `GOEXPERIMENT=simd`, packed F32 | PyTorch 2.15 CPU |
|---:|---:|---:|---:|---:|
| 8 | 103.34 ms | 90.82 ms | 41.68 ms | 154.73 ms |
| 16 | 154.84 ms | 158.86 ms | 71.89 ms | 158.28 ms |
| 24 | 218.19 ms | 226.16 ms | 98.33 ms | 155.75 ms |
| 32 | 327.33 ms | 294.75 ms | 123.48 ms | 152.19 ms |

The two F64 modes produced byte-identical logits. Packed F32 matched the highest-scoring token at all 3,840 scored positions and had a maximum absolute logit difference of 0.000184 after rounding up. Go heap after the first forward was 0.47 GB with raw weights and 2.54 GB with either resident mode. That initial eight-token forward, which includes resident weight preparation, took 101.94 ms with raw weights, 321.85 ms with packed F64, and 272.69 ms with packed F32.

With `-tags bf16resident` on M2 Pro, widening the activation matrix once
per projection reduced exact TinyLlama prompt latency from 167.80 ms to
145.25 ms at 16 tokens, 235.01 ms to 199.68 ms at 24, and 303.62 ms to
265.79 ms at 32. The paired run used Go 1.27.4, eight workers, two prompts,
and four alternating launch orders. All vocabulary logits matched bit
for bit, including the one-, four-, and eight-token controls.

Sharing resident BF16 weight decoding across six activation rows improved
four exact F64 products on M2 Pro by 3.4–8.2%. With Go 1.27.4,
`-tags bf16resident`, and eight workers, a 16×2048 by 2048×2048 product
went from 0.811 ms to 0.745 ms and a 24×2048 by 2048×32000 product from
10.621 ms to 9.936 ms. Both paths returned identical bits in every
matrix case. The paired TinyLlama runs also returned identical logits
at 1, 4, 8, 16, 24, and 32 tokens.

In the ordinary ARM64 build on M2 Pro, exact raw BF16 TinyLlama
prefill took 430.28 ms at 40 tokens, 455.70 ms at 48, 532.40 ms at 56,
and 633.11 ms at 64. The previous builds took 964.25 ms, 982.61 ms,
1253.62 ms, and 1233.81 ms respectively. The paired measurements used
Go 1.27.4, eight workers, and two prompts across four alternating
launch orders. Every vocabulary logit matched bit for bit.

On physical Apple M2, the ordinary Go build can use exact F64 AMX
tiles for raw BF16 prefill. In a paired M2 Pro TinyLlama run with eight
workers, the 64-token median fell from 611.94 ms to 307.85 ms,
the 96-token median from 1879.61 ms to 415.84 ms, and the 128-token
median from 2465.89 ms to 541.73 ms. All vocabulary logits matched
bit for bit. Repeated matrix benchmarks over the tested shapes
improved at one, four, eight, and twelve workers.

The same M2 AMX kernel speeds up shorter prefill workloads with enough
work to amortize packing. On M2 Pro with eight workers, TinyLlama
medians went from 158.51 ms to 133.66 ms at 16 tokens, 222.24 ms to
177.76 ms at 24, and 308.07 ms to 183.31 ms at 31. Every vocabulary
logit matched bit for bit. Smaller partial tiles keep the NEON path.

Reusing the widened AMX activation buffers reduced Go allocation
traffic on M2 Pro from 367.60 MiB to 172.89 MiB per 64-token TinyLlama
forward and from 733.63 MiB to 466.58 MiB at 128 tokens. Median latency
stayed near 295 ms and 544 ms, respectively, and the full vocabulary
logits matched bit for bit.

With `-tags bf16resident` on M2 Pro, the compact weights can use the
same exact F64 AMX kernel. The paired TinyLlama median went from
693.81 ms to 295.31 ms at 64 tokens and from 1317.14 ms to 553.68 ms
at 128 tokens. Every logit matched bit for bit in both the raw and
resident comparisons. Raw-weight medians changed by less than 0.5%
after sharing the kernel.

The same exact AMX kernel also covers raw and compact resident prefill
through 256 tokens. On M2 Pro, 256-token TinyLlama prefill fell from
4447.98 ms to 1117.26 ms in the ordinary raw build, and from
2305.45 ms to 1170.69 ms with compact resident BF16 weights.
The Go builds returned bit-identical vocabulary logits in both
comparisons.

For stateless one-token BF16 inference on M2 Pro, the SIMD resident build used the value projection directly after proving the query and key projections finite. Warm TinyLlama median latency improved from 25.13 ms to 21.56 ms, with identical full logits. Four- and eight-token controls also matched exactly. The optimization applies to single-token `Forward` calls and has no KV cache to populate.

## Native CPU BLAS on M2 Pro and Linux

On M2 Pro, the 512-token SmolLM2 float32 prompt took **127.50 ms** with checkpoint-layout weights and the BLAS route, compared with 150.10 ms for legacy loading, 137.82 ms for PyTorch and 137.18 ms for the faster llama.cpp mode. All engines returned the same highest-scoring token at each of the 1,184 tested positions. On Linux, PyTorch still led the 512-token fixtures on the final four-worker hosts. [Matched CPU forwards, model loads and matrix views](internal/benchcompare/leadership/evidence/hf-layout-cpu-20261205/README.md)

With a caller-owned output and an explicit BLAS route, a 384 × 16 by 16 × 512 float32 product took 14.81 µs on eight M2 Pro workers, down from 65.93 µs. Go allocation fell from 786,714 to 48 bytes per call. [Routed output timings, hashes and allocations](internal/benchcompare/leadership/evidence/routed-output-20261204/README.md)

GoAI's opt-in BLAS backend multiplied two rows by a transposed 1024×2048 float64 weight matrix in 109.5 µs on M2 Pro with 12 workers and caller-owned output. NumPy took 489.1 µs and PyTorch took 488.3 µs. Across 38 workloads, the native backend led both libraries by at least 5% on 12 float64 cases and 9 float32 cases at that worker count. On the allocating 1024-square float64 product, GoAI took 3.350 ms, NumPy 3.093 ms and PyTorch 3.101 ms. [Both precisions, all worker counts and Linux results](internal/benchcompare/leadership/evidence/native-blas-20261203/README.md)

## Float64 CPU matrix products on M2 Pro, AMD EPYC and Arm Neoverse

With 12 workers on M2 Pro, the portable Go 1.27.4 build multiplied a row by a transposed 2048×2048 matrix in 0.287 ms. The previous build took 5.959 ms, NumPy 0.502 ms and PyTorch 0.502 ms. For the same workload with four workers, portable GoAI took 1.141 ms on EPYC 9V74 and 0.450 ms on Neoverse-N2. NumPy and PyTorch led on both Linux hosts. Results include allocating calls, reused outputs, both gradients and contiguous controls. [Full 24-workload comparison](internal/benchcompare/leadership/evidence/cpu-f64-transposed-20261203/README.md)

## Current system — live, honest, spectackle-sourced

> This section is measured on **the machine this repo is checked out on right
> now** and regenerated from the [spectackle](spec/) bench store — the single
> source of truth — by `scripts/bench-host.sh`. Every number carries its tool
> version and a machine *frame* (os/arch/cpu/ram/gpu), so gaps are honest and
> per-host: a result from an Apple AMX machine is never silently compared to a
> Zen 3 AVX2 one. Re-run `scripts/bench-host.sh all` (or the cron) to append a
> fresh, dated version.

**Host & tool versions** (auto-captured each run; run `scripts/bench-host.sh manifest`):

| Component | Version |
|---|---|
| Host | Linux x86_64, AMD **Ryzen 7 5700G** (Zen 3, 8C/16T), 30 GiB |
| GPU | NVIDIA **RTX 3060** 12 GB, driver 610.43.03 |
| GoAI | `go1.26.5`, `GOEXPERIMENT=simd` (AVX2 CPU path) |
| GoAI CUDA | pip CUDA-12 wheels in `.venv-cuda` (cudart/cublas/nvrtc, no system toolkit) |
| torch (CPU) | **2.13.0+cpu** (OpenBLAS), numpy **2.4.4** — in `.venv` |
| torch (CUDA) / vLLM | **2.11.0+cu130** / vLLM **0.25.1** — in `vllm-venv` |
| llama.cpp | prebuilt **Vulkan** `b10012` (runs on Vulkan 1.4.341; no nvcc) |

### CPU GEMM 1024³ — GoAI SIMD vs the installed BLAS incumbents *(measured 2026-07-28)*

Same machine, same shape, same thread count (16). GoAI = `count=10` mean;
Python = 15-rep median after 3 warmups. Higher GFLOP/s is better.

| Precision | GoAI (AVX2) | numpy 2.4.4 | torch-cpu 2.13.0 | Best incumbent | Verdict |
|---|--:|--:|--:|---|---|
| **f32** | 351 GFLOP/s ±6 | 417 ±65 | **530 ±74** | torch 530 | **torch 1.51×** ahead (numpy 1.19×) |
| **f64** | 90.5 GFLOP/s ±1 | **271 ±33** | 163 ±16 | numpy 271 | **numpy 3.0×** ahead (torch 1.8×) |

**Honest read:** on this Zen 3 host GoAI's pure-Go AVX2 GEMM trails the
BLAS-backed incumbents — 1.5× behind torch (f32), 3× behind numpy (f64). This
does **not** contradict the M2-Pro "parity" result below: that number used
Apple's **AMX** matrix coprocessor, a hardware path with no Zen 3 equivalent.
The gap here is the honest cost of a portable pure-Go kernel versus decades-tuned
OpenBLAS, and it is a booked optimization front (blocked/packed micro-kernel,
`internal/simd` FMA GEMM). Note the incumbents' high variance (±65–74) — BLAS
thread-pool + turbo jitter; GoAI's is ±1–6.

*Persisted:* `spectackle call bench '{"op":"ls"}' | grep cpu/GEMM` →
`cpu/GEMM_{f32,f64}_1024/{goai-simd,torch-cpu-2.13.0,numpy-2.4.4}`.

### GPU decode — GoAI-CUDA vs llama.cpp, matched Q4_K *(GoAI measured 2026-07-29)*

Fresh GoAI `-tags cuda` decode on this RTX 3060 (fused CUDA-graph path, pip CUDA-12
wheels), decoding the real Q4_K_M GGUF files directly (native Q4_K + Q6_K blocks —
the same weights llama.cpp reads), paired with llama.cpp Vulkan Q4_K_M measured on
this same RTX 3060 (2026-07-18). Persisted to spectackle under
`gpu/*_Q4KM_decode/{goai-cuda,llamacpp-vulkan-prior}`.

| Model (Q4_K_M, single-stream decode) | GoAI-CUDA | llama.cpp Vulkan | Verdict |
|---|--:|--:|---|
| Mistral-7B-Instruct | 47.2 tok/s | 59.1 | llama.cpp **1.25×** (GoAI Q4_K coherent — 24/24 tokens match its own Q8) |
| Qwen2.5-1.5B | 164.6 | 214.9 | llama.cpp **1.31×** |
| Qwen2.5-3B | 93.6 | 121.9 | llama.cpp **1.30×** |

**Honest read:** at matched Q4_K precision llama.cpp leads **~1.25–1.31×** on
single-stream decode across model sizes — consistent with the prior campaign's
figures, so the incumbent gap is real and reproduced. GoAI's Q4_K decode is
coherent (its output matches its own Q8 path 24/24 for Mistral-7B; smaller Qwen
models diverge more from Q8 — the expected sensitivity of a 4.5-bit quantization
on a smaller model, not a decode fault). A separately-measured GoAI Q8
TinyLlama-1.1B decode runs at **201.8 tok/s** (no matched-precision llama.cpp Q8
figure on file to pair).

> **llama.cpp freshness note:** the llama.cpp figures are the prior same-hardware
> measurements; a fresh re-run is pending because the current prebuilt Vulkan
> tarballs (`b10012`, `b10173`, `ubuntu-vulkan-x64`) ship without
> `libllama-common.so.0`, so `llama-bench` won't link — completing it needs a
> self-contained prebuilt (pre-common-split) or a from-source build.

---

On December 4, one-worker SIMD GoAI on M2 Pro fitted 17 of the original 17
binary SVM fixtures faster than scikit-learn and both upstream C++ LIBSVM
builds. With fourteen additional small RBF fixtures, it led on 24 of 31.
The 99-row high-C fit took 0.111 ms for GoAI and 0.114 ms for serial
LIBSVM. [All shapes, timing boundaries and model quality](internal/benchcompare/leadership/evidence/svc-small-rbf-20261204/README.md)

For masked-diffusion generation on M2 Pro, the fastest tested GoAI SIMD and
PyTorch 2.15.0 eager CPU latencies were 2.549 and 2.705 ms at vocabulary
4,096, and 7.510 and 11.065 ms at vocabulary 32,768. PyTorch led at one
thread. GoAI led at each setting from two through twelve.
[Full CPU sweep](internal/benchcompare/leadership/evidence/m2-diffusion-cpu-20261203/README.md)

## Scoreboard at a glance

| Category | Benchmark | GoAI | Best incumbent | Verdict |
|---|---|---|---|---|
| GPU LLM decode, matched Q4_K (single stream) | Mistral-7B, RTX 3060 | 49.6 tok/s (Q4_K) | llama.cpp Q4_K_M 59.1 | llama.cpp 1.19× (same precision class, §1) |
| GPU LLM decode, matched Q8 (single stream) | Qwen2.5-0.5B, RTX 3060 | 316 tok/s (Q8) | llama.cpp Q8 306 | **GoAI 1.03×** (same precision class, §1) |
| GPU LLM prefill | TinyLlama pp128, RTX 3060 | 5,600 tok/s | vLLM 10,729 | vLLM 1.9× ahead (open front) |
| Multi-request serving throughput, matched f32-acc | 64 concurrent ctx128, RTX 3060 | 4,571 (f32-acc) | vLLM 5,096 (f32-acc, measured, this HW) | vLLM 1.11× at matched precision; GoAI's f16-acc path is a precision trade, not like-for-like (§1) |
| CPU GEMM f32 1024³ | M2 Pro, `GOEXPERIMENT=simd` | ≈2,590 GFLOP/s | torch-cpu ≈2,584 | **parity** (pure-Go path ≈2,100) |
| CPU GEMM f32, >L2 shapes | 512×2048×4096, M2 Pro | 1,695 GFLOP/s (raw AMX) | Accelerate 1,294 | **GoAI +31%, in pure Go** |
| Classical ML fit | 6 methods on the §5 dataset | see §5 and the RBF update above | scikit-learn | GoAI leads the measured M2 RBF fit and the historical ensemble fits. The older §5 table identifies its own versions. |
| CPU tokenizer encode | GPT-2 BPE 1 MB, M2 Pro | ≈28.2 MB/s (6.7M tok/s) | tiktoken Rust 18.8 | **GoAI 1.50×** (237,208-token parity) |
| GPU matmul (Apple) | Queued resident f32 1024³, M2 Pro | 5,097 GFLOP/s | MLX 4,831, torch-mps 4,743 | GoAI led 8/8 campaigns (§4) |
| Apple-GPU LLM decode | 17.7 M-param toy, M2 Pro | 236 tok/s | llama.cpp Metal 723 | ≈3.1× behind at toy size (see caveat) |
| Apple-GPU LLM decode, f16 KV | TinyLlama-1.1B Q4_K_M, 64 generated tokens from an empty cache, M2 Pro | 195.9 tok/s | llama.cpp b12774 185.2 tok/s | GoAI led all eight campaigns (§2) |
| Apple-GPU short prefill, f16 KV | Same model and machine, 16-token prompt | 1,139.8 tok/s | llama.cpp b12774 996.5 tok/s | GoAI led all eight campaigns |
| Apple-GPU prefill, f16 KV | Same model and machine, 1,024-token prompt | 2,399.9 tok/s | llama.cpp b12774 2,148.5 tok/s | GoAI led all eight campaigns |
| Apple-GPU cached append, f16 KV | Same model and machine, 256 tokens after a 1,536-token prefix | 1,961.6 tok/s | llama.cpp b12774 1,751.6 tok/s | GoAI led all eight campaigns with fast cached attention enabled |
| AdamW training step | GPT dim512/6L seq256, M2 Pro | **Metal 16,485 tok/s** | torch-mps 9,889 | **GoAI 1.67×** via resident objective + optimizer state (§6) |
| Vision fwd/train (toy) | ViT+CNN 32²/batch-8, M2 Pro | see §7 | torch-mps | 1.4–9.4× behind; ViT attention dispatch gaps closed |

Losses are listed with the same care as wins — each has a diagnosed cause and,
where one exists, a booked lever (see
[Where GoAI loses today](#where-goai-loses-today) and
[Not yet measured](#not-yet-measured--booked-benchmark-tasks)).

---

## 1. Single-stream LLM decode on an NVIDIA GPU — vs llama.cpp and vLLM

*RTX 3060, real GGUF checkpoints, greedy decode, coherence-gated output;
llama.cpp prebuilt Vulkan via `llama-bench -ngl 99`; measured 2026-07-16/18,
re-validated on current main. Source: docs/benchmarking.md, sections "The
decode scoreboard", "Q4 across scales", "Three-way head-to-head".*

GoAI's CUDA decoder (built from scratch on nvrtc + cuBLAS, CUDA-graph
capture, Q4_K weights resident in ggml's own super-block format) vs the
incumbents on identical model files:

**Like-for-like Q4_K decode** — GoAI's Q4_K graph vs llama.cpp's **Q4_K_M**,
the same precision class (both approx 4.5 bits/weight), identical
GGUF-derived weights:

| Model | GoAI Q4_K graph | llama.cpp Q4_K_M | GoAI vs llama.cpp |
|---|---:|---:|---:|
| TinyLlama-1.1B | 258.4 tok/s | 328.0 | 0.79× |
| Qwen2.5-1.5B | 175.0 tok/s | 214.9 | 0.81× |
| Qwen2.5-3B | 98.4 tok/s | 121.9 | 0.81× |
| Mistral-7B | 49.6 tok/s | 59.1 | 0.84× |

- **At matched Q4_K precision llama.cpp leads 1.19–1.27×**, and the gap
  narrows as the model grows (1.27× at 1.1 B → 1.19× at 7 B) — the
  weight-bandwidth story: the bigger the model, the more decode is bound by
  weight bytes, and the more GoAI's 0.5625-bytes/weight Q4_K format and a
  near-ceiling GEMV (matrix-vector multiply) claw back llama.cpp's iterative
  quantization-encoder plus fused-attention margin. llama.cpp stays ahead at
  every measured scale, but by less at 7 B.

**Like-for-like Q8 decode** — GoAI's Q8 graph vs llama.cpp's Q8 (both 8-bit).
The one scale with a head-to-head Q8 pair is Qwen2.5-0.5B (too small to
quantize to Q4_K):

| Model | GoAI Q8 graph | llama.cpp Q8 | GoAI vs llama.cpp |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 316 tok/s | 306 | **1.03×** |

- **GoAI's Q8 graph path edges llama.cpp's Q8 here.** GoAI's Q8 decode was not
  measured at the four larger scales, so no Q8 comparison is drawn there.

**llama.cpp Q8 at the larger scales — single-system reference only.** These
8-bit numbers have **no** GoAI Q8 counterpart and are a different precision
class from GoAI's Q4_K above (8-bit vs approx 4.5-bit), so no cross-quant
speedup is computed against them; listed for context:

| Model | llama.cpp Q8 |
|---|---:|
| TinyLlama-1.1B | 244 tok/s |
| Qwen2.5-1.5B | 166 |
| Qwen2.5-3B | 87 |
| Mistral-7B | 41.6 |

- **Quality is gated, not assumed**: each run must produce the verified
  answer (e.g. "Paris"), a gate that caught a real tokenizer bug parity
  tests could not see; at 7B, Q4_K decode is token-for-token identical to
  Q8 over the whole measured run.

Against the professional serving engines (TinyLlama-1.1B, batch = 1, same
GPU, 2026-07-18 — vLLM 0.25.1 runs fp16 with eager mode + Triton attention,
its documented pip-only setup), each engine ran a **different precision**, so
there is no single cross-engine winner; the numbers are listed per system and
a speedup is drawn only within one precision class:

| Engine | Precision | Decode tg128, batch=1 |
|---|---|---:|
| GoAI | Q4_K | 257 tok/s |
| llama.cpp | Q4_K_M | 328 tok/s |
| llama.cpp | Q8 | 244 tok/s |
| vLLM | fp16 | 103 tok/s |

The only like-for-like decode pair here is GoAI Q4_K vs llama.cpp Q4_K_M (257,
the same run reported as 258.4 above, vs 328) — **llama.cpp leads 1.27×**,
consistent with the Q4_K table. vLLM's batch-1 fp16 decode (103) reflects its
eager-mode + Triton setup, not a Q4/Q8 comparison.

| Engine | Precision | Prefill pp128, batch=1 |
|---|---|---:|
| GoAI | f16 | 5,600 tok/s |
| vLLM | fp16 | 10,729 tok/s |
| llama.cpp | Q8 | 8,474 tok/s |

Like-for-like at 16-bit float, **vLLM leads GoAI 1.9×** on prefill (its fused
FlashAttention). llama.cpp's 8,474 is an 8-bit-precision point, not part of
that ratio.

Full-step batched decode (22 layers + final-norm + logits GEMM), ctx128, at
**matched f32 GEMM-accumulate precision** (the like-for-like comparison —
both engines accumulate in f32):

| Concurrency | GoAI (f32-acc) | vLLM‡ | Winner |
|---|---:|---:|---|
| 64  | 4,571§ | **5,096** | vLLM 1.11× |
| 256 | 6,219§ | **7,466** | vLLM 1.20× |
| 512 | 6,643§ | **8,721** | vLLM 1.31× |
| 64, ctx512 | 3,621† | **4,367** | vLLM 1.21× |

Those GoAI numbers are the f32-**activation** path (per-GEMM conversions +
unfused elementwise). A later fused-forward pass — f16 activations end-to-end
plus residual-into-GEMM-epilogue and f16 attention-IO fusion (both verified
bit-identical) — **narrows the matched-precision gap to rough parity**:
same-session at matched f32-accumulate, fused GoAI decode measures b64 5,454
vs vLLM 5,252 (≈1.0× after the ≈4% logits adjustment) and b256 7,864 vs 7,811
(≈0.97×), up from the 0.90× of the f32-activation path. So the honest current
read is **near-parity at matched precision on short context**, with vLLM still
ahead at long context (its FlashDecoding) — and the fused f16-accumulate path
remains GoAI's fastest deployable (≈1.2×, precision trade). Measurement carries
±10% run-to-run GPU-clock/vLLM variance, so parity is claimed cautiously.

So **at matched precision vLLM's decode kernels were faster** (≈1.1–1.4× on the
unfused f32-activation path) — its FlashAttention + mature GEMM scheduling. GoAI's edge appears only with a
**precision trade**: on GeForce it auto-enables **f16 GEMM-accumulate**
(`CUBLAS_COMPUTE_16F`, exploiting consumer-Ampere's 2× f16-accumulate tensor
rate that vLLM leaves on the table by defaulting to f32). That path —
validated token-identical to f32 on TinyLlama — on GoAI's fastest
conversion-free forward (f16 activations end-to-end) lifts throughput to
≈6,100 / ≈9,080 full-step (≈**1.20× / 1.22×** vs vLLM's f32-acc default
@64/256), but it is **not** a like-for-like kernel comparison (lower
accumulate precision). Honest verdict:
**capability parity reached; raw decode-kernel throughput still favors vLLM at
matched precision; GoAI pulls even-to-ahead in practice only via its GeForce
f16-accumulate optimization.**

\* llama.cpp is a single-stream engine here — no continuous batching, so its
aggregate equals the single-stream rate.
† Full-step f16-KV GQA decode on the synthetic layer stack (throughput is
weight-value-independent, so representative of the real model); only the
argmax reduction (<1%) is omitted. GoAI now has a PagedAttention-style paged
KV pool + continuous batching (admit/evict, validated bit-identical to eager).
§ GoAI forced to f32 GEMM-accumulate (`GOAI_CUDA_F16ACC=0`) to match vLLM's
precision (all four points measured this session).
‡ vLLM 0.25.1, **measured on this same RTX 3060** (not a published figure) —
`BATCH=<n> testdata/vllm_ctx_sweep.py`, f16, CUDA graphs on, decode-marginal
(prefill cancelled by a two-point gen-length subtraction), same
2026-07-20 session. This corrects an earlier draft that used vLLM's stale
published 4,655 (an older/eager number) and wrongly implied ≈2× at
saturation — vLLM's continuous batching scales with batch too, so the honest
gap is small. Still booked: a real-model end-to-end run with variable
sequence lengths + real scheduling.

**Verdict by regime:** single-user chat (batch-1 decode) — no clean
cross-engine winner, because each engine ran a different precision; at matched
Q4_K, llama.cpp's Q4_K_M leads GoAI 1.27×, and at matched Q8 GoAI edges
llama.cpp 1.03× (Qwen2.5-0.5B), while vLLM's eager-mode fp16 batch-1 path
(103 tok/s) is config-limited, not a precision-matched result. Prompt
processing — vLLM's fused FlashAttention leads 1.9×
(GoAI's attention is cuBLAS-batched, not fused; the GEMMs themselves already
run at ≈51% of the card's f16 peak, near the cuBLAS ceiling). Many
concurrent users — GoAI now HAS the paged KV + continuous-batching
capability (PagedAttention-style paged pool + block tables, admit/evict
scheduling, CUDA-graph-captured f16-KV GQA decode), all validated
bit-identical to eager decode — the ≈18× **capability** gap is closed. But on
raw decode-kernel throughput, measured head-to-head on this same RTX 3060 **at
matched f32-accumulate precision, vLLM is still ≈1.1–1.4× faster** (its
FlashAttention + mature GEMM scheduling). GoAI reaches even-to-slightly-ahead
in practice (up to ≈1.2× @ctx128/b64–256 on its fastest f16 forward) only by auto-enabling f16
GEMM-accumulate on GeForce — a validated (token-identical) precision trade
vLLM doesn't take by default, not a like-for-like kernel win. And at long
context vLLM leads regardless (ctx512: vLLM 1.21×, its FlashDecoding). So the
honest verdict is **capability parity, vLLM's decode kernels still faster at
matched precision** — the open lever is a fused FlashAttention/FlashDecoding
kernel (shared with prefill, booked `SPEC-worker-linux-amd64-cuda.md`
§ROADMAP). Prefill remains the larger open front. Earlier drafts of this row
overclaimed (a stale-baseline ≈2×, then an unmatched-precision 1.08× "win");
both are corrected here.

## 2. LLM inference on Apple silicon — vs llama.cpp Metal

### Routed MoE and shared-latent attention on Metal

On December 13, 2026, we ran three alternating GoAI and llama.cpp b13171 process pairs on the 32 GiB M2 Pro. Each pair used the same checkpoint, KV precision, token IDs, and sequence length. Values below are median tokens/s shown as **GoAI / llama.cpp**. GoAI used Go 1.27.5. llama.cpp used all-GPU offload, Flash Attention, eight host threads and 512-token batches. The fixed token at position `i` was `1 + (i*997)%2000`. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

| Model | KV precision | pp32 | pp64 | pp128 | pp512 |
|---|---|---:|---:|---:|---:|
| DeepSeek-V2-Lite-Chat Q4_K_M | F16 | 222.4 / 287.0 | 304.3 / 439.8 | 401.9 / 586.6 | 514.5 / 832.9 |
| Qwen3-30B-A3B Q4_K_M | F16 | 175.4 / 215.2 | 250.8 / 320.7 | 353.4 / 436.4 | 512.6 / 624.1 |
| Two-layer Mixtral Q4_K_M fixture | F32 | 7,590 / 11,963 | 13,360 / 26,197 | 18,586 / 35,204 | 25,742 / 47,037 |

DeepSeek-V2-Lite at depth 1,536 decoded at **52.8 / 64.5 tok/s** over 32 tokens, or **18.9 / 15.5 ms/token**. From 1.61 GB of logical active GGUF weights per token and a 185 GB/s device read probe, the implied bandwidth was **46% / 56% of the probe**. The compact GoAI F16 cache takes 60.75 MiB at 2,048 tokens. The measured llama.cpp allocation scales to 540 MiB at the same capacity.

GoAI DeepSeek prefill rose from 176.8 to 514.5 tok/s at 512 tokens and from 171.5 to 304.3 tok/s at 64. Batched attention cut the isolated F16-cache 512-token kernel from 73.4 to 3.75 ms. The output's relative L2 difference was below 2e-6. Across five full-model logit samples, all argmax tokens matched, and the maximum relative L2 difference was 0.008.

The new DeepSeek 512-token trace spent 561 ms in grouped expert projection and 200 ms preparing and projecting latents. At decode depth 1,536, rectangular attention and its latent projections took 6.6 ms per profiled token. Disabling F16 score reuse reduced decode to 23.3 tok/s. Switching to the compact F32 cache measured 52.6 tok/s.

At 64 tokens, grouped expert projections took 203 ms in Qwen3 and 3.48 ms in the Mixtral fixture. Routing took 0.41 ms and 0.019 ms. llama.cpp finished the corresponding whole passes in about 200 ms and 2.44 ms. On Qwen3.6-35B-A3B, the indexed expert projections used 286 ms at 64 tokens and 37 of 40 layers switched to grouping at 128. The local Qwen4 checkpoint declares the `qwen4exp` architecture, which the Metal loader rejected.

### Cached Qwen3.5 prefill on M2 Pro

On December 13, 2026, Qwen3.5-9B Q4_K_M processed a 512-token chunk after 8,192 cached tokens at **286.3 tok/s** with GoAI and **279.8 tok/s** with llama.cpp b13171. The medians come from three alternating pairs on a 32 GiB M2 Pro, using Go 1.27.5, Metal, and binary16 KV caches. The preceding GoAI build measured 246.4 tok/s in a separate run. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

GPU timestamps for the model's eight attention layers averaged 26.7 ms at depth 8,192 and 2.9 ms with an empty cache. The cached prefix added 23.7 ms per layer. The optimized path stages one K/V tile per group of up to four query heads and retains float32 matrix products and softmax.

Reproduce the GoAI measurement with `BenchmarkQuantQwen35Metal/ctx8192`, `-benchtime=1x`, and `GOAI_BENCH_QWEN35_GGUF` set to the checkpoint. Run `llama-bench` on the same checkpoint with `-ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -fa on -t 8 -r 1 -p 512 -n 0 -d 8192`.

### F16 TinyLlama on Metal

On December 13, 2026, the M2 Pro ran F16 TinyLlama at **2454.6 tok/s for pp512** and **78.2 tok/s for tg128**. On the same checkpoint, llama.cpp b13171 reached **2700.5** and **81.9 tok/s**. These are medians from three alternating sessions with binary16 KV storage. GoAI used Go 1.27.5 and included greedy sampling in its decode timing. The isolated 5,632 × 2,048 F16 projection streamed about 179 GB/s, or 97% of the read probe. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

Run `BenchmarkTinyLlamaDenseMetal` with `GOAI_TINYLLAMA_GGUF` set to the F16 checkpoint and `-benchtime=3x`. Compare with `llama-bench -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -fa on -t 8 -r 3 -p 512 -n 128 -d 0` on the same file. Metal reads the original F16 weights and uses float32 activations and results. Logits from the F32 KV path matched the CPU reference across 64,000 values with a maximum absolute difference of 0.000044.

### High-concurrency Metal batches

On December 13, 2026, a 32 GiB M2 Pro ran Q4_K_M checkpoints with 128-token independent prompts, 32 decode steps, and F16 KV. The table shows median tokens/s from three alternating process pairs using Go 1.27.5 and llama.cpp b13171. Total throughput includes both prompt processing and decode. The prior GoAI path appended prompts one token per sequence at a time. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

| Model | Sequences | Prior GoAI total | GoAI total | llama.cpp total | GoAI decode | llama.cpp decode |
|---|---:|---:|---:|---:|---:|---:|
| TinyLlama 1.1B | 64 | 1,277 | 2,094 | 1,994 | 1,431 | 1,311 |
| TinyLlama 1.1B | 128 | 1,310 | 2,148 | 2,041 | 1,808 | 1,404 |
| Llama 3.2 3B | 64 | 469 | 736 | 734 | 521 | 528 |
| Llama 3.2 3B | 128 | 493 | 766 | 747 | 570 | 560 |

GoAI packs prompts through `BatchedLlamaPrefiller.Prefill` and uses `Decode` for the generated steps. llama.cpp runs `llama-batched-bench -ngl 99 -fa on -t 8 -ctk f16 -ctv f16 -b 2048 -ub 512 -npp 128 -ntg 32` with `-npl` set to the sequence count and `-c` set to 160 times that count. Both process independent prefixes. GoAI also computes argmax while decoding.

The batched decoder reuses row-major F16 expansions under the existing Metal weight-cache budget. This retained about 2.02 GB for TinyLlama and 4.00 GB for Llama 3.2 in these runs. With no retained cache, the measured Q6_K down projection dropped from 1.07 to 0.78 ms at 128 rows and from 2.51 to 1.42 ms at 256 rows. At 64 rows, the older tiled path remained faster than paying for a Q6_K expansion on every invocation, so it remains the fallback when the cache is full.

The serial-parity test includes 64 and 128 sequences. On trained checkpoints, 12 of 12 sampled continuation rows matched serial argmax, with maximum relative L2 logit difference 0.000665. Changing the Q6_K zero point made the CPU projection parity test fail.

### Single-sequence TinyLlama decode on Metal

On December 13, 2026, TinyLlama Q4_K_M measured **202.4 tok/s** for tg128 on the M2 Pro, up from **195.8 tok/s** on the preceding GoAI build. llama.cpp b13171 measured **193.0 tok/s** on the same checkpoint and binary16 KV. The medians come from three alternating sessions with Go 1.27.5. GoAI includes greedy sampling and a one-token prefill. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

GPU timestamps counted **203 dispatches per token**, down from **288**. The mapped kernel writes rotated queries and binary16 cache entries directly from QKV projection in 21 of 22 layers. The remaining layer uses the interleaved rotary/cache append kernel. The one-row RMSNorm trace fell from 0.41 to 0.18 ms across 45 calls. The residual-plus-norm path also combines two operations for projections without a fused residual epilogue.

All seven frozen-token samples kept the same argmax as the preceding GoAI build. Across 224,000 logits, the largest sample relative L2 difference was 0.00032 and the largest absolute difference was 0.00437. Mutation tests caught incorrect rotary signs in both append kernels and an incorrect residual update. The tested SwiGLU projection fusions reduced dispatch count but slowed full-model decode.

Run `BenchmarkMappedTinyLlamaMetalDecode` with `GOAI_TINYLLAMA_GGUF` set to the checkpoint. Compare with `llama-bench -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -fa on -t 8 -r 4 -p 0 -n 128 -d 0` on the same file.

### Mapped dense Llama and batched decode

On December 11, 2026, GoAI with Go 1.27.5 used **0.70 GB peak physical footprint** for Llama-3.2-3B-Instruct Q4_K_M on a 32 GiB M2 Pro. The previous uploaded decoder used **10.88 GB**, and llama.cpp b13171 used **0.62 GB**. Each run used a 4,096-token capacity, a 512-token prompt, and eight decode steps. Peak physical footprint comes from macOS `time -l`. File-backed weight pages can contribute to RSS, so the two measures differ. GoAI prefill reached 666 tok/s and decode reached 71 tok/s. llama.cpp reached 772 and 72 tok/s on the same phases. [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

`gpu.NewQuantMetalFromGGUF` maps the weights, reads embeddings by row, and uses temporary prefill scratch. It stores keys and values in binary16 for supported head widths. `gpu.NewBatchedQuantMetalFromGGUF` shares those weights across sequence slots. Keep the `gguf.OpenRaw` handle open until the decoder is released.

Aggregate decode throughput in tokens/s at a 128-token prefix and 32 decode steps per sequence. Both engines used the same Q4_K_M checkpoint and binary16 KV storage. GoAI's `Decode` includes greedy argmax. The reference uses `llama-batched-bench -ngl 99 -fa on -ctk f16 -ctv f16 -c 2048 -b 2048 -ub 512 -npp 128 -ntg 32 -npl 1,2,4,8`.

| Model | Engine | 1 sequence | 2 sequences | 4 sequences | 8 sequences |
|---|---|---:|---:|---:|---:|
| TinyLlama-1.1B | GoAI | 185 | 234 | 461 | 875 |
| TinyLlama-1.1B | llama.cpp b13171 | 188 | 207 | 383 | 735 |
| Llama-3.2-3B | GoAI | 73 | 94 | 180 | 357 |
| Llama-3.2-3B | llama.cpp b13171 | 75 | 92 | 164 | 307 |

For float32 SmolLM2-135M-Instruct on M2 Pro, GoAI led all ten workload
medians against llama.cpp, PyTorch MPS and MLX. It won 75 of 80 individual
campaign comparisons. At eight tokens GoAI took 5.218 ms and llama.cpp
with Flash Attention disabled took 5.270 ms. All engines matched
432 tested greedy tokens using the same weights and float32 K/V.
[All six configurations, timings and accuracy](internal/benchcompare/leadership/evidence/m2-smollm2-f32-incumbents-20261203/README.md).

On December 3, 2026, GoAI led llama.cpp v1.1.0 in **19 of 19 workload
medians** on an M2 Pro running TinyLlama-1.1B Q4_K_M with matching f16 K/V.
The eight paired campaigns covered eight empty-context prompts, six
cached appends and five single-token generation depths. Generating 64
tokens from an empty cache measured 195.9 tokens/s for GoAI and
185.2 for llama.cpp. The comparison enabled fast cached attention.
[Full workload table, hardware, samples and replay](internal/benchcompare/leadership/evidence/m2-short-decode-20261203/README.md).

The short-context generation change matched all 24,960,000 tested logits.
The separate opt-in cached-append mode changes the softmax reduction
order. It matched all 1,344 tested greedy tokens in its own comparison.
[Default and fast cached attention accuracy](internal/benchcompare/leadership/evidence/m2-f16-cache-flash-20261203/README.md).

The measurements below use earlier builds and model configurations.

*M2 Pro. Identical 17.7 M-parameter F32 GGUF exported by
`internal/benchcompare/exportgguf`, llama.cpp `llama-bench`, 2026-07-14,
independently reproduced 2026-07-20. Source: docs/benchmarking.md §T607.*

| Engine | Prefill (pp64) | Decode (tg64) |
|---|---:|---:|
| llama.cpp Metal (2026-07-20 session) | 17,397 ± 11,973 tok/s | 723 ± 36 tok/s |
| GoAI Metal batched decoder (same session) | 8,613 tok/s | 236 tok/s |

Honest reading: at this **toy size** decode is ≈3.1× behind (4.2× in the
2026-07-14 session — llama.cpp's own number moves between sessions);
llama.cpp's prefill error bar spans ±11,973 tok/s, so only decode is a
stable comparison. 17.7 M parameters is far below production size, and
Apple's Accelerate BLAS alone nearly saturates a model this small.

**Production scale (current-main attribution, 2026-08-17).** The 2026-07-20
T887 row (GoAI 9.9 tok/s decode and 82 tok/s pp64) is superseded. It predated
the intervening cooperative/vectorized quant kernels, f16 weight cache,
attention work, and recorder improvements, and its GoAI prefill arm also
materialized every logits row while llama-bench retained only the last.

The current campaign uses the identical 668,788,096-byte TinyLlama-1.1B
Q4_K_M file on the same M2 Pro, five alternating fresh-process pairs, batch
one, one generation warmup, positions 0..63, and last-row-only pp64. The strict
arm repairs a one-line llama-bench b10450 parser omission so both engines can
use f32 KV; the shipping arm runs the unmodified incumbent with explicit f16 KV
and FlashAttention auto.

| TinyLlama-1.1B Q4_K_M, M2 Pro (median of 5) | GoAI Metal | llama.cpp b10450 | Incumbent / GoAI |
|---|---:|---:|---:|
| Decode tg64, f32 KV, FA off | 172.0 tok/s | 179.5 tok/s | 1.043× |
| Prefill pp64, f32 KV, FA off | 1,517.9 tok/s | 1,699.0 tok/s | 1.119× |
| Decode tg64, shipping configs | 172.2 tok/s (f32 KV) | 196.8 tok/s (f16 KV, FA auto) | 1.143× |
| Prefill pp64, shipping configs | 1,517.9 tok/s (f32 KV) | 1,772.7 tok/s (f16 KV, FA auto) | 1.168× |

**Opt-in f16-KV follow-up (2026-08-18).** `NewQuantF16KV` now closes the
storage-semantics difference on Metal while leaving `NewQuant` unchanged. Five
new fresh-process pairs against the same pinned incumbent produced:

| TinyLlama-1.1B Q4_K_M, f16 KV (median of 5) | GoAI Metal | llama.cpp b10450 | Incumbent / GoAI |
|---|---:|---:|---:|
| Decode tg64 | **178.4 tok/s** | 195.5 tok/s | 1.096× |
| Prefill pp64 | 1,516.2 tok/s | 1,772.4 tok/s | 1.169× |

Against the preceding GoAI f32-cache shipping median, decode improves 1.036×
and prefill is neutral at 0.999×. The stronger same-process trained-model gate
measures 1.031-1.036× at ctx512, 1.050-1.063× at ctx1024, and 1.062-1.069× at
ctx1536 across three campaigns, with 76/76 greedy tokens unchanged and logit
NRMSE 0.000170697. This is a promoted feature gain, not an overall leadership
claim: llama.cpp still leads decode by 1.096× and prefill by 1.169×. Raw
samples and pins are in
`internal/benchcompare/leadership/evidence/m2-metal-f16kv-20260818`.

**Current mixed-QKV and sampling-boundary refresh (2026-08-18).** After the
mixed-quant QKV prefill promotion, five alternating shipping pairs measure
GoAI at 178.5 tok/s tg64 and 1,592.4 tok/s pp64 versus pinned llama.cpp b10450
at 193.311717 and 1,770.109320 tok/s. The remaining incumbent factors are
1.082979× and 1.111598×.

Those llama-bench cells are **forward-only**: its generation loop calls
`llama_decode` and synchronizes but never reads or samples logits. GoAI's
historical harness additionally copied all 32,000 logits through `Step`.
Removing only that copy changes same-session tg64 by 1.00181× (178.96 to
179.28 tok/s), so it does not explain or erase the incumbent lead.

Real sampled generation is a separate matrix cell. For temperature 0.8,
Top-K 40, Top-P 0.9, Metal now selects candidates from the resident coherent
buffer and returns only K pairs. Ten alternating trained-model pairs preserve
the exact 70-token sequence and improve 153.97 to **163.67 tok/s (1.06301×)**.
There is no llama-bench comparator for this cell because llama-bench does not
sample. Raw samples and contracts live in
`internal/benchcompare/leadership/evidence/m2-metal-resident-topk-20260818`.

This is now a narrow, configuration-dependent frontier rather than a 20×
kernel-maturity deficit. GoAI's exact in-situ timestamp profile attributes
75.90% of encoder time to Q4_K/Q6_K matvecs, but matched end-to-end decode is
only 4.34% behind; that does not justify a speculative leaf rewrite. The extra
shipping gap includes a real f16-KV/FlashAttention capability difference.

The July MLX 230.6 tok/s result remains useful historical context, but it is not
part of this current matched matrix: it used MLX-native 4-bit weights, pp56, and
an older session rather than the identical GGUF/KV contract. Full hashes, raw
samples, commands, semantic boundaries, and Metal trace omissions are retained
under
`internal/benchcompare/leadership/evidence/m2-llamacpp-attribution-20260817`.

A December 6 recheck of matched float32 SmolLM2 inference on M2 Pro found lower GoAI medians on all seven workloads. A 128-token prompt took 9.237 ms versus 13.224 ms for MLX 0.32.5, and 32 generated tokens took 144.944 ms versus 182.150 ms. All top-logit choices and greedy continuations matched across the four paired campaigns. [Protocol, timings and numerical checks](internal/benchcompare/leadership/evidence/m2-dense-matmul-20261203/README.md#december-6-model-recheck).

In December, GoAI and MLX 0.32.5 ran a matched float32 attention operator
on the same M2 Pro. At 256 queries over a 1,536-token prefix, GoAI’s default
dispatch took 3.356 ms, explicit FlashMM took 1.883 ms and MLX took 1.219 ms.
[All nine attention shapes and independent numerical checks](internal/benchcompare/leadership/evidence/m2-mlx-cached-attention-20261203/README.md).

A subsequent M2 kernel reduced the long-prefix FlashMM time to
1.094 ms versus 1.220 ms for MLX. On the full quantized TinyLlama
model, GoAI led seven of eight empty-context prompt lengths. llama.cpp led
all six cached appends. [Matched operator and model results](internal/benchcompare/leadership/evidence/m2-register-attention-20261203/README.md).

What the batched recorder architecture is worth *within* GoAI on this machine is
measured precisely:

| GoAI path (M2 Pro) | Rate | vs per-op dispatch |
|---|---:|---|
| Llama decode, batched Metal | 263 tok/s | **24×** (per-op Metal: 7.5–160 tok/s by config) |
| Llama decode, batched Vulkan/MoltenVK | 245 tok/s | **21×** |
| Llama prefill, one batched `StepN` | 11,068 tok/s | **36–41×** over sequential steps |
| Long context @1920 KV | 72 tok/s | 17.6× via cooperative online-softmax attention |

## 3. Pure-Go CPU inference — the no-toolchain path

*M2 Pro, `GOEXPERIMENT=simd` f32 fast path (the default build stays
bit-exact scalar). Source: docs/benchmarking.md, f32 campaign §T656–T664 and
CPU serving arc T762/T777–T793.*

The same GPT forward (512 dim, 6 layers, 256 tokens) through the pure-Go CPU
campaign — AMX GEMM, NEON vectorized exp/GELU/softmax, profile-driven:

| CPU f32 GPT | Before | After campaign | Speedup |
|---|---:|---:|---:|
| Forward | ≈1,250 tok/s | **≈13,600 tok/s** | ≈10.9× |
| Training step | ≈1,325 tok/s | **≈1,930 tok/s** | 1.48× (now matmul-bound at the AMX ceiling) |

Serving-path levers on the CPU decode/prefill path (all output-exact,
bit-identical or machine-epsilon-gated): sparse MoE decode 4.0–7.8× per
token, batched prompt prefill up to 6.7× across all 31 architectures,
DeepSeek's absorbed-latent attention cache at 6.7× less KV memory, O(1)
recurrent decode for RWKV/Mamba/Jamba, and a latency-aware thread pool for
1.68× end-to-end decode.

**Q8_0 whole-model gap closed (2026-08-22):** the original dim-256,
500-step cell has now been rerun from one Go 1.26.6 binary at eight threads.
After discarding only the first sample, Q8_0 measures **251.8 ms** versus
**316.2 ms** for float: Q8_0 is **1.256× faster** (`p=0.002`, n=10), reversing
the stale 8.8× loss. Encoded weights reduce allocation bytes by 38.69%, though
allocations rise 22.04%, so allocator work remains an independent front.

A new production CPU harness measures 64 forward-only steps on the identical
TinyLlama-1.1B Q4_K_M GGUF. GoAI records 32.203 tok/s with exact digest
`ea3df5516f17df83`; pinned llama.cpp v0.2.0 records 88.2–115.2 tok/s across
two process medians. This is a directional loss signal, **not a matched
leadership ratio**: GoAI uses f32 KV while this llama-bench accepts f16 KV, and
the token streams differ. Evidence:
`internal/benchcompare/leadership/evidence/m2-cpu-quant-decode-20260822`.

**Production CPU allocation progress (2026-08-22):** eager QuantSwiGLU now
reuses its private gate projection for the fused activation/product. Against
merged main, ten retained alternating fresh-process medians reduce the same
64-step boundary from 2.211 to **1.982 s** (`-10.35%`, `p=0.011`), allocated
bytes by **25.04%**, and allocations by **5.22%**, with exact digest
`ea3df5516f17df83` throughout. The 5,632-wide leaf middle is 10.18% faster and
falls from 49,800 to 64 B/op. Recorded execution keeps the explicit graph.
This is an internal gain, not a refreshed llama.cpp ratio; that comparison
remains unmatched. Evidence:
`internal/benchcompare/leadership/evidence/m2-cpu-swiglu-inplace-20260822`.

**ARM64 Q4_K progress (2026-08-21):** the M2 single-token Q4_K path now fuses
nibble unpack, affine dequantization and dot-product reduction in one NEON
pass. Against the scalar mainline control, QMatMul improves **7.77×** at
M1/N64/K1024 and **4.73×** at M1/N4096/K1024; the recurrent quantized Mamba2
decode step improves **2.94×** (349.2 → 118.8 µs). All cells use n=10 after
discarding the first sample, `p=0.000`, with unchanged allocation counts. In
that Q4_K-only campaign the untouched Q6_K recurrent cell was flat
(`p=0.853`). Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q4k-fused-dot-20260821`.

**ARM64 Q6_K progress (2026-08-21):** the adjacent Q6_K M1 path now fuses
six-bit unpack, signed sub-block scaling and dot reduction in one NEON pass.
Against the scalar same-binary control, the K=4096 row dot improves **10.65×**,
QMatMul improves **10.26×** at M1/N64/K1024 and **6.05×** at
M1/N4096/K1024, and recurrent quantized Mamba2 improves **3.59×**
(364.3 → 101.6 µs). Every time cell has `p=0.000`, n=10 after first-sample
removal, and unchanged allocations; Q4_K is flat (`p=0.853`) as the negative
control. Reported QMatMul B/s is logical f32 work, not physical bandwidth.
Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q6k-fused-dot-20260821`.

**ARM64 Q5_K progress (2026-08-21):** the remaining Q4_K/Q5_K/Q6_K selector
asymmetry is closed: the Q5_K M1 path now inserts its fifth-bit plane into the
packed nibbles and fuses affine dequantization with the activation dot. Against
the scalar same-binary control, the K=4096 row dot improves **7.24×**, QMatMul
improves **6.99×** at M1/N64/K1024 and **4.53×** at M1/N4096/K1024, and
recurrent quantized Mamba2 improves **2.93×** (364.3 → 124.5 µs). Every Q5_K
time cell has `p=0.000`, n=10 after excluded warm-up, and unchanged allocation
counts; Q6_K is flat (`p=0.684`) as the negative control. Maximum
scalar-relative error over 100 arbitrary raw rows is 9.36e-6, more than 10×
below the 1e-4 contract. These K-quant gains do not close or restate the
separate Q8_0 8.8× whole-model gap, and they are not yet matched llama.cpp CPU
leadership claims. Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q5k-fused-dot-20260821`.

**ARM64 Q3_K progress (2026-08-21):** the Q3_K M1 path now reconstructs its
two-bit plane and inverted high mask, applies signed sub-block scales, and
reduces each superblock against f32 activations in one NEON call. Against the
scalar same-binary control, the K=4096 row dot improves **6.84×**, QMatMul
improves **6.56×** at M1/N64/K1024 and **4.51×** at M1/N4096/K1024, and
recurrent quantized Mamba2 improves **3.05×** (392.3 → 128.7 µs). Every Q3_K
time cell has `p=0.000`, n=10 after excluded warm-up, and unchanged allocation
counts; Q5_K is flat (`p=0.247`) as the negative control. Maximum
scalar-relative error over 100 arbitrary raw rows is 1.59e-5, below the 1e-4
contract. This is an internal ARM64 result, not a matched llama.cpp CPU
leadership claim. Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q3k-fused-dot-20260821`.

**ARM64 Q2_K progress (2026-08-21):** the final scalar K-quant selector edge
now unpacks its two-bit streams, applies affine scale/min coefficients, and
widens into an eight-bank f64 dot reduction after preserving the format's f32
dequantization order. Against the scalar same-binary control, the K=4096 row
dot improves **4.55×**, QMatMul improves **4.53×** at M1/N64/K1024 and
**3.30×** at M1/N4096/K1024, and recurrent quantized Mamba2 improves
**2.53×** (374.2 → 147.9 µs). Every Q2_K time cell has `p=0.000`, n=10
after excluded warm-ups, and unchanged allocation counts; Q5_K is flat
(`p=0.247`) as the negative control. The observed maximum scalar-relative
error over 100 arbitrary raw rows is 0; an earlier f32-accumulation pilot
failed the 1e-4 cancellation gate and was not retained. This is an internal
ARM64 result, not a matched llama.cpp CPU leadership claim. Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q2k-fused-dot-20260821`.

**ARM64 Q8_0 progress (2026-08-21):** the common 8-bit M1 path now widens
signed quants, applies each f16 block scale, and reduces the entire row in one
NEON call instead of executing the portable per-element f64 loop. Against the
same-binary scalar selector, the K=4096 row dot improves **14.84×**, QMatMul
improves **4.09×** at M1/N64/K1024 and **2.50×** at M1/N4096/K1024, and
recurrent quantized Mamba2 improves **1.93×** (169.60 → 87.98 µs). Every Q8_0
time cell has `p=0.000`, n=10 after first-sample removal, and unchanged
allocation counts; the untouched Q6_K recurrent cell is flat (`p=0.579`). The
maximum scalar-relative error over 100 arbitrary raw rows is 2.93e-5, below
the 1e-4 contract. Reported leaf and QMatMul B/s is logical f32 work, not
physical memory bandwidth. This is an internal ARM64 win; the refreshed
dim-256 whole-model cell above now retains the gain, while a semantically
matched llama.cpp CPU comparison remains required for a leadership claim. Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q8-fused-dot-20260821`.

**ARM64 Q4_1 progress (2026-08-22):** exact GGUF wire type 3 support now
includes quantization, eager/raw reading, dequantization, and QMatMul. The M2
single-token path fuses nibble unpack, affine `q*d+m` dequantization, and the
f32 activation dot in one allocation-free NEON call. Ten fresh processes give
**6.04×** over the portable fused row-dot, **5.69×** for M1/N64/K1024 QMatMul,
and **4.18×** for M1/N4096/K1024. Against pinned llama.cpp, its already-Q8_1
dot is faster (120.595 versus 826.35 ns), while GoAI's direct-F32 boundary is
**1.33×** faster than llama.cpp activation quantization plus dot (826.35 versus
1,096.090 ns). Because Q8_1 changes activation precision and inputs are not
shared byte-for-byte, this remains an explicitly unmatched boundary, not a
cross-library leadership claim. Evidence:
`internal/benchcompare/leadership/evidence/m2-arm64-q4-1-fused-dot-20260822`.

### Tokenizer throughput — pure-Go BPE vs tiktoken

*M2 Pro, GPT-2 / r50k_base vocab, one 1,000,116-byte corpus, single-threaded
both sides. Both emit the **identical 237,208 tokens** (bit-exact parity — the
fairness anchor). GoAI = `go test -bench` average; tiktoken = best-of-9, its most
flattering measure, so the ratios if anything under-sell GoAI. Source:
`nlp/bpe_throughput_test.go`, companion
`internal/benchcompare/tokenizer_compare.py` (tiktoken 0.13.0). T882.*

| GPT-2 BPE, 1 MB | GoAI pure-Go | tiktoken (Rust core) | GoAI |
|---|---:|---:|---:|
| Encode | **≈28.2 MB/s** (6.7M tok/s) | 18.8 MB/s (4.5M tok/s) | 1.50× faster |
| Decode | **≈470 MB/s** (111M tok/s) | 392 MB/s (93M tok/s) | 1.20× faster |

GoAI's allocation-free byte-pair merge (§T625, tiktoken's own `byte_pair_merge`
algorithm in pure Go) tokenizes faster than tiktoken *as delivered to the host
language*: the tiktoken figure is end-to-end through its Python binding, which
materializes the 237k-token list a Python application consumes, whereas a Go
application gets a native `[]int32` with no cross-language marshalling. tiktoken's
`encode_ordinary` fast path measures the same ≈18.9 MB/s, so the gap is not a
special-token-scan artifact. The honest framing: this is a library-delivery win,
not a claim that pure Go out-computes the Rust core in isolation.

## 4. GEMM and core kernels — vs Accelerate, PyTorch, NumPy

GoAI led both PyTorch MPS and MLX in 63 of 67 matched float32 matrix
comparisons on M2 Pro. An 8×2048 by 2048×2048 queued product fell from
207.1 to 81.7 µs. MLX measured 81.3 µs. For trained
SmolLM2-135M-Instruct, an eight-token prompt fell from 28.59 to
5.57 ms. [Matrix samples, trained forwards and accuracy](internal/benchcompare/leadership/evidence/m2-dense-matmul-20261203/README.md).

*M2 Pro, f32, `GOEXPERIMENT=simd`; paired A/B medians. Source:
docs/benchmarking.md ADR-0026/ADR-0027 sections and the full comparison
matrix §T606.*

| Shape | GoAI NEON | GoAI raw AMX (pure Go) | Accelerate (cgo) | Winner on this box |
|---|---:|---:|---:|---|
| 256³ | 428 | 537 | 1,116 | Accelerate |
| 1024³ | 758 | ≈2,100 | ≈2,590 | Accelerate — **≈1.0× torch-cpu** |
| 2048³ | — | **2,325** | 2,100 | raw AMX (+11%) |
| 512×2048×4096 | — | **1,695** | 1,294 | raw AMX (+31%) |

- GoAI dispatches per shape to the measured winner. With a C toolchain it
  **matches PyTorch's CPU GEMM** (which uses the same Apple AMX hardware via
  Accelerate); with `CGO_ENABLED=0` — no C toolchain at all — the hand-written
  Plan9-assembly AMX kernel still reaches ≈2,100 GFLOP/s at 1024³, and on the
  large, cache-exceeding shapes it **beats Accelerate (and therefore the
  PyTorch/NumPy stack) outright, in pure Go**.
- The **default build** (no `GOEXPERIMENT=simd`) deliberately stays on the
  bit-exact f64-accumulating kernel (≈68 GFLOP/s at 1024³): correctness-first
  is the contract (§V10); speed is opt-in and parity-gated (rtol 2e-3,
  ADR-0021).
- Journey for context: 42× behind torch-cpu (scalar, 2026-07-06) → parity →
  ahead on >L2 shapes (2026-07-15).

Other kernels vs the same-box incumbents:

| Kernel | GoAI best | Incumbent | Gap |
|---|---:|---:|---|
| Conv2D (same per-call transfer+sync contract) | 253 GFLOP/s (Metal) | torch-mps 133 | **GoAI 1.9×** |
| Multi-head attention forward on M2 Pro, 512 tokens, 8 heads, 8 workers | 0.369 ms (native BLAS) | PyTorch CPU SDPA 0.685 ms | [Layouts, worker counts and full trained prompts](internal/benchcompare/leadership/evidence/cpu-prompt-attention-20261204/README.md) |
| MatMul f32 1024³ on GPU, queued resident | 5,097 GFLOP/s | MLX 4,831, torch-mps 4,743 | GoAI led 8/8 M2 campaigns on December 3 |

### Real image FFTs

The mixed-radix CPU implementation reduced the one-worker 720×1280
float32 forward transform from 56.90 to 5.74 ms on M2 Pro. In a separate
12-worker run the same shape took 1.12 ms in GoAI and 0.42 ms in SciPy.
SciPy led on most shapes. GoAI led both directions for 127×257 images
and 128 independent 400-sample rows at 12 workers.
[Forward and inverse timings, memory, errors and reproduction](internal/benchcompare/leadership/evidence/m2-fft-20261231/README.md).

With additional ARM64 vectorization and four-column processing, the
paired one-worker 720×1280 forward median fell from 6.28 to 4.27 ms.
In a separate 12-worker comparison GoAI took 0.90 ms on this case
and SciPy took 0.49 ms. GoAI led both directions on the 127×257
and 128×1×400 cases at 12 workers. SciPy still led most comparisons.
[Vectorized kernels, worker memory and repeat measurements](internal/benchcompare/leadership/evidence/m2-fft-blocks-20261231/README.md).

Combining input conversion with the first radix-four stage and
vectorizing radix seven reduced the M2 Pro single-worker 3×224×224
forward median from 713 to 453 µs and the inverse from 747 to 493 µs.
At 12 workers GoAI led SciPy on nine of 22 transforms. SciPy still
led on 720×1280 video in both directions.
[Fused FFT timings, worker scratch and numerical checks](internal/benchcompare/leadership/evidence/m2-fft-fused-20261231/README.md).

## 5. Classical ML — vs scikit-learn

Leave-one-out predictions no longer refit the model for every row. With
4,096 rows and 20 features on one M2 Pro worker, linear regression takes
1.44 ms and Gaussian naive Bayes 1.26 ms. scikit-learn's `cross_val_predict`
takes 7.87 and 3.47 s. Its closed form for ridge regression is 2.3× faster
than GoAI on that regression.
[All sizes, worker counts, checks and limits](internal/benchcompare/leadership/evidence/m2-leave-one-out-20270101/README.md)

On a separate 4096×20 fixture, guarded Cholesky reduced one-worker
leave-one-out regression from 1.81 to 0.25 ms. At twelve workers GoAI
took 0.152 ms versus 1.513 ms for NumPy QR and 0.630 ms for RidgeCV
with a positive penalty. Ill-conditioned or high-leverage inputs retain
QR and can pay for both methods.
[Prediction errors, fallback costs and reproducible comparisons](internal/benchcompare/leadership/evidence/m2-press-20270101/README.md).

Gaussian naive Bayes leave-one-out validation on 1024 rows with
100 features fell from 1.40 to 0.44 ms at one worker. In a separate
twelve-worker comparison, GoAI took 0.152 ms versus 1.623 ms for a
vectorized NumPy implementation and 215.41 ms for scikit-learn refits.
All three returned identical labels.
[Fold comparisons, allocation costs and interval checks](internal/benchcompare/leadership/evidence/m2-nb-loo-20270101/README.md).

On 1024×64 inputs, one-worker k-NN leave-one-out regression took
1.33 ms on M2 Pro versus 3.12 ms with scikit-learn's fastest tested
self-excluding search. At twelve workers the corresponding times
were 0.36 and 3.04 ms. A direct NumPy mean led on uniform regression
with every other row as a neighbor.
[k-NN fold timings, duplicate rows and numerical checks](internal/benchcompare/leadership/evidence/m2-knn-loo-20270101/README.md).

On the December 30 M2 Pro SVC suite, three linear label benchmarks exceeded
1,000× against scikit-learn's SVC.predict. On 8,192 noisy training rows,
2,048 predictions took 6.76 µs with GoAI and 85.90 ms with SVC.predict.
NumPy evaluating cached linear weights was slightly faster than GoAI on
that fixture. Computing the complete scores was 29.25× as fast as
scikit-learn's decision_function.
[All 33 prediction cases, fit measurements and numerical checks](internal/benchcompare/leadership/evidence/m2-svc-20261230/README.md)

Sharing four SVC supports across eight queries on ARM64 reduced
784-feature RBF score time for 97 queries from 917 to 319 µs at
12 workers on M2 Pro. A single score fell from 52.43 to 26.93 µs.
In the external run GoAI took 216 µs for 396 digits-parity RBF
scores versus 6955 µs for scikit-learn. All 7953 labels matched the
preceding GoAI build. Two linear labels differed from scikit-learn.
[All 37 cases, memory costs and reproduction](internal/benchcompare/leadership/evidence/m2-svc-tiles-20261231/README.md)

On M2 Pro at one worker the digits parity linear SVC fit fell from
35.61 to 26.76 ms and the RBF fit from 10.44 to 7.61 ms. Scikit-learn
took 55.95 and 16.75 ms respectively. All 37 expanded fit reports
matched the preceding GoAI build. Kernel columns now share up to
8 MiB of idle buffers across fits.
[SVC fitting, memory, working-set checks and reproduction](internal/benchcompare/leadership/evidence/m2-svc-working-20261231/README.md).

With binary features, a 512×1024 RBF fit on M2 Pro fell from
32.84 to 1.78 ms at one worker. Scoring 129 held-out rows fell
from 6.108 to 0.247 ms. FAISS and NumPy took 0.312 ms together
with the same coefficients. Continuous scoring took about 10%
longer at 12 workers in the repeat.
[Binary kernel timings, continuous controls and quality checks](internal/benchcompare/leadership/evidence/m2-svc-binary-20261231/README.md).

Splitting continuous SVC queries across support vectors reduced
four 1024-feature scores from 760 to 269 µs at 12 workers on M2 Pro.
Opt-in support packing took 218 µs and retained 8.32 MB of extra
model data. Direct NumPy took 210 µs. In a separate three-build
repeat, the preceding continuous control stayed within 0.3%.
[Short-query results, fit costs and controls](internal/benchcompare/leadership/evidence/m2-svc-short-20261231/README.md).

On M2 Pro with a 12-worker limit, the updated CART split scan reduced
the 4000-row tree fit from 6.730 to 4.234 ms and allocations from 1185
to 102 per fit. In a separate comparison, a 32-class entropy tree fit
in 4.798 ms versus 231.445 ms for scikit-learn. Both models had low
held-out accuracy on this synthetic problem, 14.2% and 13.6% respectively.
All 15 fitted trees matched the previous GoAI build.
[CART fit times, accuracy and reproduction](internal/benchcompare/leadership/evidence/m2-cart-fit-20261231/README.md).

Counting binary features by class reduced a 4096×512 sparse tree
fit on M2 Pro from 125.74 to 2.53 ms at one worker. A separate
run took 2.37 ms in GoAI versus 20.28 ms with scikit-learn on
prebuilt CSC input. The 16-tree forest on that data took 13.67 ms
versus 26.47 ms and scored 79.69% versus 78.32%. On the wider
1024-feature forest, scikit-learn led in accuracy by 18.55 points.
[Binary tree and forest timings, model checks and memory](internal/benchcompare/leadership/evidence/m2-cart-bits-20270101/README.md).

On 2048×512 sparse binary inputs, the regression tree fit fell from
52.31 to 2.84 ms at one worker and the eight-tree forest from 317.92
to 19.21 ms. In a separate comparison against prebuilt scikit-learn
CSC input, GoAI fit the tree 2.55× and the forest 1.15× as fast.
Forest holdout RMSE was 0.2945 for GoAI and 0.2943 for scikit-learn.
[Regression fit times, model parity and memory](internal/benchcompare/leadership/evidence/m2-cart-regression-20270101/README.md).

On M2 Pro, the 100-tree random forest classifier fit 3.48× as fast as
scikit-learn with all cores and scored 91.30% versus 91.13% accuracy.
Histogram boosting predicted 1.46× as fast as all-core XGBoost on the
same 8,192 held-out rows, with 88.43% versus 91.54% accuracy.
[Tree and ensemble timings, quality checks and memory costs](internal/benchcompare/leadership/evidence/m2-ensemble-20261230/README.md)

The updated histogram classifier fit 20,000 rows in 29.85 ms on M2 Pro
at 12 workers, down from 48.49 ms. On the separate held-out comparison,
GoAI fit the 4000-row classifier in 22.10 ms and predicted 8192 rows
in 0.343 ms. All-core XGBoost took 76.53 and 0.987 ms respectively.
Accuracy remained 88.43% in GoAI versus 91.54% in XGBoost.
[Boosting benchmarks, controls and reproducibility](internal/benchcompare/leadership/evidence/m2-boost-20261231/README.md)

On M2 Pro at 12 workers the default 50-round histogram classifier
on 20000×20 data improved from 38.23 to 33.52 ms. On the shared
4000-row synthetic training fixture, 30 rounds with WithGBMNewtonLeaves
took 6.66 ms and reached 89.55% held-out accuracy versus 18.87 ms
and 88.43% for 100 default rounds. At 100 rounds the optional Newton
update reached 91.72% in 18.49 ms.
[Equal-round comparisons, log loss and memory](internal/benchcompare/leadership/evidence/m2-boost-newton-20261231/README.md).

Counting byte-valued features reduced a one-worker 2048×512 sparse
binary histogram regression fit from 54.06 to 11.08 ms on M2 Pro.
In a separate twelve-worker comparison the same fit took 5.12 ms
versus 18.09 ms for XGBoost, both with held-out R² of 0.6508. The
sparse classifier scored 63.48% versus 65.04% for XGBoost.
[Discrete boosting fit times, quality and memory](internal/benchcompare/leadership/evidence/m2-discrete-gbm-20270101/README.md).

With exact splitting, the one-worker 2048×512 binary regression fit
fell from 185.04 to 19.78 ms on M2 Pro. At twelve workers, continuous
regression fell from 24.16 to 17.61 ms. In a separate twelve-worker
comparison on the binary fixture, GoAI took 9.39 ms versus 97.06 ms
for exact XGBoost and 33.77 ms for XGBoost histogram. All three scored
0.6508 held-out R² to four decimals.
[Exact boosting performance, control algorithms and quality](internal/benchcompare/leadership/evidence/m2-exact-gbm-20270101/README.md).

On eight-level features, exact regression boosting fell from 43.50 to
9.13 ms at one worker and 17.43 to 8.50 ms at twelve on M2 Pro. In a
separate serial run GoAI took 8.95 ms versus 17.01 ms for histogram
XGBoost, with held-out R² of 0.5618 versus 0.5551.
[Ordinal boosting measurements, accuracy and numerical checks](internal/benchcompare/leadership/evidence/m2-ordinal-gbm-20270101/README.md).

On five PCA fixtures, GoAI was 2.22–7.50× as fast as scikit-learn's
full SVD on M2 Pro. The automatic solver was faster than GoAI on both tall
matrices. GoAI led by 2.20–6.24× on the three wide matrices.
[Solver choices, accuracy and raw PCA timings](internal/benchcompare/leadership/evidence/m2-pca-20261230/README.md)

On December 30, five M2 Pro runs measured median speedups of 3.56× for
ordinary least squares, 6.16× for 5-NN fit plus queries and 6.85× for
Gaussian naive Bayes. DBSCAN ranged from 10.43× to 25.99×
on four datasets. A fifth, fully connected dataset allowed a single scan
and reached 1045.70× at the median. A follow-up series measured 4.84×
for Lloyd K-means fitting and 3.59–6.82× for Gaussian mixture scoring,
probabilities and labels on held-out observations.
[Inputs, correctness checks and individual runs](internal/benchcompare/leadership/evidence/m2-classic-20261230/README.md)

The December depth-12 decision-tree comparison repeated the original 4,000-row training fixture. On eight M2 Pro workers, GoAI fit it in 1.308 ms and scikit-learn 1.9.1 in 15.343 ms. Their held-out accuracies were 511/512 and 512/512 respectively. [Ten fixtures, Linux results, prediction quality and allocations](internal/benchcompare/leadership/evidence/cart-fit-20261204/README.md)

The small-RBF extension adds fourteen overlapping and separated datasets.
[31-fixture comparison with C++ LIBSVM and scikit-learn](internal/benchcompare/leadership/evidence/svc-small-rbf-20261204/README.md)

The December SVC comparison uses 17 fixtures and checks training convergence
and held-out predictions. In the one-worker M2 Pro SIMD build, solving the
free linear coefficients together reduced breast-cancer fit time from 1.432
to 0.392 ms and overlapping linear fit time from 3.948 to 1.989 ms.
The table below records the earlier single-dataset experiment.
[Matched revisions, scikit-learn and native C++ timings](internal/benchcompare/leadership/evidence/svc-linear-20261204/README.md)

*M2 Pro, identical synthetic dataset (n=4000, d=20, 3 classes) written to a
shared CSV so both sides fit the exact same rows. Fit time, ms, minimum over 5
runs each side. scikit-learn 1.9.0 / numpy 2.5.1 (versions recorded per §V13).
Source: SPEC §T713–§T716/§T881, harness `classic/perfcompare_test.go` + committed
companion `testdata/bench_sklearn.py`.*

| Method | GoAI | scikit-learn | Verdict |
|---|---:|---:|---|
| Gradient boosting (100 trees) | 134 | 1,232 | **GoAI 9.2× faster** |
| Random forest (100 trees) | 80.8 | 271 (1 job) / 96 (all cores) | **GoAI faster than both** — GOMAXPROCS goroutines beat scikit-learn's own `n_jobs=-1` here |
| Gaussian naive Bayes | 0.42 | 0.66 | **GoAI 1.6× faster** |
| Decision tree (max_depth 12) | 18.1 | 13.9 | scikit-learn 1.3× (mature Cython splitter) |
| SVC (RBF kernel) | 6.8 | 3.4 | scikit-learn 2.0× (libsvm, decades-tuned C) |
| k-NN fit (k=5) | 4.5 | 0.27 | scikit-learn faster **at fit** — GoAI eager-builds the query index (note) |

In the historical comparison above, GoAI led on both ensembles and Gaussian naive Bayes. scikit-learn 1.9.0 led on the individual tree, RBF SVC and k-NN fit. The December comparisons use newer revisions and additional held-out datasets.

The July k-NN table above measured fit. In December, portable GoAI with
12 workers predicted 512 held-out rows in 1.175 ms and scikit-learn 1.9.1
auto took 1.889 ms. Including a fresh fit gave 4.652 ms for GoAI and
2.163 ms for scikit-learn. [Serial and parallel results](internal/benchcompare/leadership/evidence/m2-knn-held-out-20261203/README.md).

A subsequent change reduced 12-worker fit plus prediction to 1.948 ms for
GoAI versus 2.176 ms for scikit-learn auto. At one worker scikit-learn
led at 3.855 ms versus GoAI’s 9.860 ms.
[Updated fit and prediction results](internal/benchcompare/leadership/evidence/m2-ball-tree-build-20261203/README.md).

With ARM64 SIMD enabled, a fresh fit and 512 predictions took
2.427 ms with one worker and 0.627 ms with 12 workers on M2 Pro.
scikit-learn auto took 3.854 and 2.209 ms. SciPy cKDTree with
uniform voting took 9.545 and 2.821 ms. [Raw timing and accuracy checks](internal/benchcompare/leadership/evidence/m2-knn-dot-20261203/README.md).

The portable 64-bit implementation subsequently completed fit and prediction on
one worker in 3.648 ms on M2 Pro, 5.061 ms on Intel Xeon 6975P-C,
and 5.194 ms on Neoverse-N2. [Matched scikit-learn and SciPy results on all three hosts](internal/benchcompare/leadership/evidence/portable-knn-20261203/README.md).

On M2 Pro with 12 workers, fitted Manhattan k-NN predicted 512 labels
from 4,096 training rows with 64 features and k=5 in 1.252 ms. SciPy
cKDTree plus voting took 24.878 ms and scikit-learn auto took 27.774 ms.
SciPy led on the three-feature Manhattan case. All 13 workloads matched
both libraries' labels at one and 12 workers.
[Timings, limitations and reproduction](internal/benchcompare/leadership/evidence/m2-knn-20261230/README.md).

With the low-dimensional indexes, the three-feature Manhattan workload
on M2 Pro took 0.109 ms for 512 fitted predictions at 12 workers.
SciPy cKDTree with voting took 0.670 ms. With one worker those times
were 0.413 and 0.977 ms. All 21 fixtures matched both SciPy and
scikit-learn labels. Fit allocations increased from 303 to 363 KB for
the three-feature case.
[Sorted-line and k-d tree timings, memory tradeoffs and reproduction](internal/benchcompare/leadership/evidence/m2-kdtree-20261231/README.md).

On the same host, Euclidean k-NN at eight features and k=5 took
0.265 ms for 512 queries with 12 workers, compared with 1.215 ms for
SciPy including voting and 17.172 ms for scikit-learn auto. At k=1,024
and 64 queries, GoAI took 0.747 ms, SciPy 1.895 ms and scikit-learn
17.755 ms. [Search thresholds, memory costs and timings](internal/benchcompare/leadership/evidence/m2-knn-euclidean-20261230/README.md).

On M2 Pro, the packed Euclidean index fit 4096 rows with 64 features
in 0.328 ms at one worker. Scikit-learn took 0.288 ms. Predicting 512
labels at k=5 took 2.98 ms in GoAI and 4.29 ms in scikit-learn. At 128
features, scikit-learn led prediction at one worker. All 28 fixtures
matched both SciPy and scikit-learn labels.
[Packed search bounds, memory and fit comparisons](internal/benchcompare/leadership/evidence/m2-knn-blocks-20261231/README.md).

With batched scans on M2 Pro, the one-worker 128-feature benchmark
took 2.79 ms for 512 predictions against 5.19 ms in scikit-learn.
The packed index now supports up to 1024 features. For 128 queries
with 784 features, scikit-learn led at one worker (2.47 versus 2.59 ms)
and GoAI led at 12 workers (0.59 versus 2.24 ms).
[Batch timings, scratch memory and wider feature sets](internal/benchcompare/leadership/evidence/m2-knn-triples-20261231/README.md).

With two-pass candidate verification, GoAI took 1.66 ms for 128
queries at 784 features with one worker, versus 2.16 ms in scikit-learn.
At 1024 features the respective times were 1.07 and 1.16 ms for 96
queries. Scikit-learn still fit both indexes faster.
[Candidate verification, timing repeats and numerical checks](internal/benchcompare/leadership/evidence/m2-knn-refine-20261231/README.md).

With the common-range packing path on M2 Pro, fitting 2048 rows
with 784 features at 12 workers took 0.24 ms versus 0.58 ms in
scikit-learn. Scikit-learn led at one worker, 0.53 versus 0.63 ms.
All 36 prediction fixtures matched both references. The new separated
clusters exposed a one-worker prediction gap, 3.49 ms for GoAI versus
0.82 ms for scikit-learn.
[Fit measurements, outlier checks and repeated timings](internal/benchcompare/leadership/evidence/m2-knn-fit-20261231/README.md).

With separate scales for compact groups, the same one-worker
separated-cluster case took 0.354 ms for GoAI, 0.815 ms for
scikit-learn and 3.564 ms for SciPy cKDTree with voting. For queries
between two groups, GoAI took 0.672 ms and scikit-learn 0.710 ms.
All 39 fixtures matched both reference label sets. The separated
case allocated 365 KB during fitting, up from 322 KB.
[Group selection, boundary queries and repeated timings](internal/benchcompare/leadership/evidence/m2-knn-regions-20261231/README.md).

On M2 Pro, exact binary search reduced one-worker prediction for
128 sparse 512-feature Manhattan queries over 4096 training rows
from 272.34 to 0.87 ms. An independent run measured 0.880 ms in
GoAI and 0.904 ms with FAISS IndexBinaryFlat and voting. FAISS
took 0.869 ms with prepacked queries. The 512-neighbor workload
traded a longer fit for faster prediction.
[Binary search, FAISS and SciPy comparisons, and continuous controls](internal/benchcompare/leadership/evidence/m2-knn-bits-20261231/README.md).

Honesty note (§B103): an earlier revision claimed "beats or matches every
method." It was measured against an **unrecorded** scikit-learn via an uncommitted
script and does not reproduce against 1.9.0 — GoAI's own numbers reproduce
exactly, but scikit-learn sped up on the tree and SVC (flipping parity/1.2× to
1.3×/2.0× behind) and the old 0.06 ms k-NN figure predated GoAI's eager ball tree.
Recording the incumbent version (§V13) and committing the companion is what makes
the scorecard rot-proof from here.

### Matrix norms and singular values

On an M2 Pro with 12 workers, GoAI computed the spectral norm of a
4096×128 one-hot matrix in 0.296 ms versus NumPy at 10.269 ms. Disjoint
columns let GoAI skip Jacobi rotations. Dense 192×192 reduced SVD took
30.710 ms versus 3.301 ms for NumPy. GoAI led on large maximum row and
column sums while NumPy led on the Frobenius norm.
[Measurements, accuracy checks and reproduction](internal/benchcompare/leadership/evidence/m2-spectrum-20261230/README.md).

Reusing the Jacobi workspace reduced the 4096×128 one-hot pseudoinverse
median from 80.20 to 1.50 ms with 12 workers. In the separate comparison
GoAI took 1.79 ms versus 25.12 ms for NumPy. NumPy and SciPy remained
faster on dense inputs. The 192×192 dense SVD median fell from 34.63 to
27.75 ms in the paired run.
[Column grouping, timings and residuals](internal/benchcompare/leadership/evidence/m2-jacobi-20261230/README.md).

With guarded bidiagonal QR on M2 Pro at 12 workers, dense 2048×48 SVD
fell from 14.210 to 1.243 ms and spectral norm from 14.118 to 0.648 ms.
The SVD allocated 38% more bytes per call. In the independent comparison,
GoAI took 1.166 ms versus 2.576 ms for NumPy and 3.044 ms for SciPy.
Both references still led on 192×192 SVD at about 3.3 ms versus 9.038 ms.
[Dense SVD, pseudoinverse and spectral norm results](internal/benchcompare/leadership/evidence/m2-reduced-svd-20261231/README.md).

Parallel construction of the singular vectors and ARM64 reflector kernels
reduced 192×192 SVD from 8.954 to 6.102 ms on M2 Pro at 12 workers.
In a separate comparison, GoAI led both NumPy and SciPy on all 21 dense
rectangular workloads at this worker limit. Both references led on all
nine square workloads, including 192×192 SVD at 3.260 ms versus 6.165 ms.
The 4096×128 one-hot pseudoinverse used about half the allocated bytes
and took 0.217 ms versus 20.323 ms for NumPy and 22.933 ms for SciPy.
[Reflector benchmarks and numerical comparisons](internal/benchcompare/leadership/evidence/m2-svd-reflectors-20261231/README.md).

Batching the bidiagonal QR rotations and reflector updates reduced the
M2 Pro 12-worker median for 320×320 SVD from 25.77 to 13.53 ms and
192×192 SVD from 6.14 to 3.80 ms. The independent 320×320 comparison
measured 13.84 ms in GoAI, 10.35 ms in NumPy and 10.27 ms in SciPy.
GoAI led both on all 21 dense rectangular operations at 12 workers.
[Rotation replay, paired timings and numerical checks](internal/benchcompare/leadership/evidence/m2-svd-sweeps-20261231/README.md).

### Householder QR and least squares

On M2 Pro at a 12-worker limit, a 256×64 least-squares fit with 128
right-hand sides took 0.329 ms in GoAI, 0.926 ms with LAPACK dgels,
1.067 ms with SciPy gelsy and 1.160 ms with NumPy. SciPy led on square
QR and on the 8192×8 QR case. LAPACK led on the 8192×8 solve.
[QR and solve results, accuracy checks and reproduction](internal/benchcompare/leadership/evidence/m2-qr-20261230/README.md).

Batched QR updates reduced the M2 Pro 12-worker 192×192 solve median
from 603 to 425 µs. In a separate comparison the 8192×8 solve took
393 µs versus 429 µs with dgels. Reusing a FactorQR result reduced
that solve to 104 µs. Explicit cached Q was faster on five of six
repeated solves.
[QR factors, repeated solves, accuracy and workspace](internal/benchcompare/leadership/evidence/m2-qr-reuse-20261231/README.md).

For repeated solves, FactorQRExplicit stores the reduced Q alongside R.
At 12 workers on M2 Pro, the 8192×8 solve took 9.85 µs versus 107.63 µs
with FactorQR. The additional setup cost broke even at about two solves.
GoAI led all three cached references on three of six shapes. SciPy with
explicit Q led the other three.
[Explicit QR construction, reuse and numerical comparisons](internal/benchcompare/leadership/evidence/m2-qr-explicit-20261231/README.md).

### Cholesky factorization and solves

At a 12-worker limit on M2 Pro, solving a dense-input 1024×1024
positive-definite system with 13 subdiagonals and eight right-hand
sides took 0.352 ms in GoAI and 6.127 ms with SciPy's dense solver.
SciPy took 0.182 ms with the band prepacked. On an unstructured
1024×1024 input, SciPy led on factorization at 2.282 ms versus 8.683 ms.
[Timing logs, memory and residuals](internal/benchcompare/leadership/evidence/m2-cholesky-20261230/README.md).

Pairing adjacent dense Cholesky columns on ARM64 reduced the 12-worker
1024×1024 factor median on M2 Pro from 9.240 to 4.792 ms. A separate
run took 4.402 ms versus NumPy at 8.551 ms and SciPy at 2.183 ms.
The 769×769 solve with 16 right-hand sides took 3.309 ms versus
4.330 ms in NumPy and 3.511 ms in SciPy.
[Panel timings, controls and reproducibility](internal/benchcompare/leadership/evidence/m2-chol-panels-20261231/README.md).

On M2 Pro at 12 workers, skipping verified zero spans reduced the
1024×1024 solve with 13 subdiagonals and eight right-hand sides from
0.351 to 0.224 ms. Starting with compact lower bands, factorization
and solving took 0.142 ms versus 0.179 ms for SciPy. Reusing the factor
took 0.056 ms versus 0.146 ms for SciPy's banded solve with a cached
factor. SciPy led on fresh tridiagonal solves from compact storage.
[Banded inputs, repeated solves and LU comparisons](internal/benchcompare/leadership/evidence/m2-chol-band-20261231/README.md).

Overlapping the next dense diagonal panel with independent row updates
and validating symmetry during the input copy reduced the longer
1024×1024 factorization median from 4.33 to 3.59 ms at 12 workers
on M2 Pro. The separate comparison took 3.56 ms in GoAI, 7.91 ms in
NumPy and 2.20 ms in SciPy.
[Dense Cholesky scheduling, solve timings and residuals](internal/benchcompare/leadership/evidence/m2-chol-lookahead-20261231/README.md).

### Pivoted LU factorization and reuse

With a 12-worker limit on M2 Pro, the 512×512 banded solve with 16
right-hand sides took 0.362 ms from a dense input. SciPy took 1.764 ms
with a dense input and 0.156 ms with the band prepacked. On the 512×512
dense factorization GoAI took 2.915 ms and SciPy took 1.625 ms.
[Factorization, repeated solves, inverse timings and residuals](internal/benchcompare/leadership/evidence/m2-lu-20261230/README.md).

On M2 Pro at 12 workers, packing dense LU panels and sharing four
forward-substitution rows reduced the 768×768 fresh solve from 6.967
to 5.357 ms. Reusing the factor reduced solve time from 680 to 436 µs
across builds. The independent reuse comparison took 435 µs in GoAI
and 257 µs in SciPy. Packing the panel requires 192 KiB of scratch
for this matrix.
[LU benchmarks, allocation tradeoffs and accuracy](internal/benchcompare/leadership/evidence/m2-lu-tiles-20261231/README.md).

Grouping eight pivots inside each ARM64 panel and vectorizing row
swaps reduced 768×768 factorization from 5.199 to 4.542 ms on M2 Pro
with 12 workers. SciPy led in a separate run at 2.519 ms versus
4.837 ms for GoAI. All 11 exported solutions and inverses matched
the prior build byte for byte at one and 12 workers.
[Grouped LU timings and reproduction](internal/benchcompare/leadership/evidence/m2-lu-groups-20261231/README.md).

### Symmetric eigenpairs

On M2 Pro at a 12-worker limit, full eigendecomposition of a 512×512
matrix with 32×32 diagonal blocks took 4.386 ms in GoAI, 16.241 ms
in NumPy and 20.316 ms in SciPy. On dense inputs of the same size
NumPy led at 21.242 ms versus 44.724 ms in GoAI. Fitting 20 PCA
components to 512×128 data improved from 1.559 to 1.358 ms.
[Eigenpair comparisons, PCA timings and residuals](internal/benchcompare/leadership/evidence/m2-eigen-20261231/README.md).

A later M2 Pro run with batched eigenvector construction reduced
the 512×512 dense full solve from 38.97 to 28.59 ms at 12 workers.
A separate comparison measured 28.81 ms in GoAI, 31.60 ms in SciPy
and 21.25 ms in NumPy. Top 32 took 20.83 ms in GoAI and 18.56 ms
in SciPy. The full solve used about 720 KiB more scratch space.
[Paired solves, PCA fits and external comparisons](internal/benchcompare/leadership/evidence/m2-eigen-panels-20261231/README.md).

With ARM64 vectorized reduction, the dense 512×512 top-32 solve
fell from 21.22 to 16.88 ms on M2 Pro with 12 workers. A separate
run took 16.60 ms versus 18.32 ms in SciPy. NumPy led on the full
spectrum at 21.11 ms versus 24.58 ms in GoAI. Fitting 20 PCA
components to 512×128 data fell from 1.116 to 0.995 ms.
[Reduction benchmarks, controls and residuals](internal/benchcompare/leadership/evidence/m2-eigen-reduction-20261231/README.md).

### Wide PCA fitting

At 12 workers on M2 Pro, fitting ten components to 32×1024 data took
0.180 ms in GoAI, 1.425 ms with scikit-learn full and 1.209 ms with
auto. The 64×512 fit requesting all 64 components improved from
4.987 to 0.871 ms over the previous GoAI build.
[Paired timings, rank-deficient cases and external comparisons](internal/benchcompare/leadership/evidence/m2-wide-pca-20261231/README.md).

### Dense PCA and least squares on ARM64

On M2 Pro, the 20000×100 PCA fit fell from 17.99 to 6.27 ms with one
worker and from 6.76 to 2.94 ms with twelve. A separate twelve-worker
run took 2.83 ms versus 2.72 ms for automatic scikit-learn PCA and
2.82 ms for NumPy covariance eigendecomposition. The 2048×384
least-squares fit fell from 5.09 to 2.67 ms at twelve workers.
[Shared covariance kernel measurements, memory and numerical checks](internal/benchcompare/leadership/evidence/m2-gram-panel-20270101/README.md).

### Ordinary least squares

On M2 Pro at a 12-worker limit, a 20000×100 fit took 1.784 ms in GoAI,
34.435 ms in scikit-learn and 1.704 ms with NumPy normal equations.
On an 8192×128 sparse fixture supplied as dense rows, GoAI took 0.662 ms
versus 0.804 ms with NumPy and 3.623 ms with scikit-learn on preconverted
CSR input. GoAI uses normal equations, which square the design matrix's
condition number.
[Fit and prediction measurements, accuracy and reproduction](internal/benchcompare/leadership/evidence/m2-ols-20261231/README.md).

On 4096×256 binary features the M2 Pro one-worker fit fell from
14.53 to 1.90 ms. At twelve workers, a separate 8192×192 sparse
binary fit took 0.593 ms versus 1.482 ms for NumPy normal equations
and 47.55 ms for dense scikit-learn. NumPy led on four of five binary
inputs at one worker.
[Binary and continuous OLS results, memory and reproduction](internal/benchcompare/leadership/evidence/m2-ols-binary-20270101/README.md).

### Multinomial logistic regression

At a 12-worker limit on M2 Pro, fitting five classes on 10000×32 data
took 8.631 ms in GoAI, 11.431 ms with scikit-learn L-BFGS and 19.365 ms
with Newton-Cholesky. L-BFGS led on the 2048×64 fit and four of seven
single-worker fits. Held-out probabilities differed from scikit-learn
by less than 1.81e-7 across all cases.
[Fit and probability benchmarks, errors and reproduction](internal/benchcompare/leadership/evidence/m2-softmax-20261231/README.md).

Batching observations and reusing identical initial Hessian blocks
reduced the M2 Pro 12-worker median for the 10000×32 fit from 8.54
to 4.63 ms. In a separate comparison GoAI took 4.61 ms, L-BFGS
11.00 ms and Newton-Cholesky 18.30 ms. At one worker L-BFGS still
led on 2048×64 and 10000×32.
[Paired fits, prediction controls and gradient checks](internal/benchcompare/leadership/evidence/m2-softmax-panels-20261231/README.md).

Compressing sparse features and reusing the upper Hessian triangle
for ARM64 Cholesky updates reduced the 4096×96 three-class fit from
5.079 to 2.513 ms at 12 workers on M2 Pro. In a separate comparison
GoAI took 2.515 ms versus 13.641 ms for scikit-learn L-BFGS on
prepacked CSR input. L-BFGS still led on the two larger single-worker
dense fits.
[Sparse and dense fits, memory and probability checks](internal/benchcompare/leadership/evidence/m2-softmax-sparse-20261231/README.md).

Sharing weights across four queries reduced single-worker probability
prediction on 4096 rows with 32 features and five classes from 461 to
211 µs on M2 Pro. PredictProbaInto took 178 µs with no allocations.
A separate run including output allocation took 197 µs in GoAI,
245 µs in NumPy and 297 µs in scikit-learn.
[Probability timings, class counts and buffer reuse](internal/benchcompare/leadership/evidence/m2-softmax-proba-20261231/README.md).

### Shallow random forests

On M2 Pro, classifying 1024 distinct rows with 100 decision stumps
fell from 351.22 to 41.76 µs at one worker. In a separate comparison
GoAI took 41.45 µs versus 3222.58 µs for scikit-learn, both scoring
83.30% accuracy. Eligible forests can use up to 50% more nodes.
[Level-order traversal, short requests and storage](internal/benchcompare/leadership/evidence/m2-forest-levels-20270101/README.md).

### Repeated prediction queries

On M2 Pro, eight native prediction APIs ran 2.48× to 35.57× faster
at one worker on 1024 queries with 16 distinct feature rows. RBF SVC fell from 1050.29 to 29.53 µs, and k-NN
classification from 494.06 to 21.08 µs. Distinct batches can incur
sampling overhead.
[Paired timings, external comparisons and output checks](internal/benchcompare/leadership/evidence/m2-query-reuse-20270101/README.md).

Adaptive sampling reduced the distinct-query check on M2 Pro from
345 to 105 ns. With 32 distinct one-hot rows among 1024 queries,
one-worker RBF scoring fell from 3213 to 121 µs. Shuffling those
queries still gave a 20.91× speedup. In a longer twelve-worker
comparison, portable forest regression on distinct queries finished
within 1% of the build before duplicate detection.
[Adaptive detection, shuffled inputs and longer controls](internal/benchcompare/leadership/evidence/m2-query-probe-20270101/README.md).

### Gaussian naive Bayes

At 12 workers on M2 Pro, predicting probabilities for 1024 rows with
784 features and ten classes took 0.420 ms in GoAI, 8.055 ms with
scikit-learn and 0.591 ms with a cached NumPy quadratic score. NumPy
led on 32-class joint scores at 0.074 ms versus GoAI at 0.176 ms.
[Fit, label, joint score and probability benchmarks](internal/benchcompare/leadership/evidence/m2-gnb-20261231/README.md).

Packing 16 query rows at a time reduced the 12-worker median for
2048×16 label prediction with 32 classes from 127.76 to 78.07 µs.
In a separate comparison, GoAI took 77.25 µs, cached NumPy took
124.96 µs and scikit-learn took 2145.62 µs. Cached NumPy still led
on joint log scores at 86.71 µs versus 142.70 µs. All 11 exported
fixtures matched the preceding GoAI build byte for byte.
[Batch scoring, accuracy checks and longer runs](internal/benchcompare/leadership/evidence/m2-gnb-tiles-20261231/README.md).

GaussianNB now supports reusable destinations through PredictInto,
JointLogLikelihoodInto and PredictProbaInto. At 12 workers on M2 Pro,
2048×16 joint scoring with 32 classes allocated 184 bytes per call
with reuse versus 573630 bytes for the standard API. The reusable
external comparison took 135.17 µs against 86.29 µs in cached NumPy.
[Buffer usage, native and portable results, and repeats](internal/benchcompare/leadership/evidence/m2-gnb-buffers-20261231/README.md).

Reusing packing buffers across work chunks reduced 32-class joint
scoring on M2 Pro from 71.46 to 59.67 µs at twelve workers. In a separate
run GoAI took 59.56 µs versus 73.29 µs in cached NumPy and 1797.17 µs
in scikit-learn. Cached NumPy still led on 64-class joint scores.
The portable eight-row loop reduced serial 32-class joint scoring from
515.66 to 444.90 µs.
[Worker buffers, portable scoring and external results](internal/benchcompare/leadership/evidence/m2-gnb-workers-20270101/README.md).

### Gaussian mixtures

At 12 workers on M2 Pro, fitting four full-covariance components on
4096×64 inputs took 19.30 ms in GoAI and 38.14 ms in scikit-learn.
Both fits reached the eight-step cap. Their held-out mean log likelihoods
were −92.636 and −92.651 respectively. With the same model parameters,
scoring 1024 rows took 0.261 ms in GoAI and 0.587 ms in scikit-learn.
Scikit-learn led on this shape with one worker.
[Mixture fit quality, scoring and reproduction](internal/benchcompare/leadership/evidence/m2-mixture-20261231/README.md).

Batching four features per solve and reusing covariance tiles reduced
the M2 Pro 12-worker median for the 4096×64 fit from 19.46 to 12.23 ms.
At one worker, scoring 1024 rows took 0.507 ms against 0.580 ms for
scikit-learn. The single-worker fit still took 43.93 ms against 34.99 ms.
Both reached the eight-step cap.
[Mixture panels, accuracy and external timings](internal/benchcompare/leadership/evidence/m2-mixture-panels-20261231/README.md).

After batching covariance updates and pairing ARM64 coefficient
loads, the 4096×64 fit improved from 11.29 to 10.01 ms on M2 Pro
with 12 workers. The portable single-worker fit improved 1.37×.
The longer native single-worker comparison measured 33.36 ms for
GoAI and 32.25 ms for scikit-learn. Both reached eight steps.
[Coefficient loads, covariance batches and repeat timings](internal/benchcompare/leadership/evidence/m2-mixture-coefficients-20261231/README.md).

Grouping observations by nonzero responsibility reduced the
single-worker fit for eight full-covariance components on 4096×32
paired-cluster data from 20.91 to 15.58 ms on M2 Pro. A separate
run took 15.36 ms versus 33.87 ms in scikit-learn. Both reached
the eight-step cap. Scikit-learn led on the single-worker diagonal
16-component fit. Grouping increased allocation traffic on parallel
fits.
[Grouped updates, repeat measurements and held-out likelihoods](internal/benchcompare/leadership/evidence/m2-mixture-groups-20261231/README.md).

GaussianMixture.EvaluateInto computes scores, probabilities and labels
in one density pass. On M2 Pro, the 1024-query full-covariance case
with 64 features took 113 µs with 12 workers and fresh outputs,
versus 315 µs for three separate calls. A separate comparison took
113 µs in GoAI and 558 µs using scikit-learn's single-pass routine.
[Mixture evaluation, output reuse and accuracy](internal/benchcompare/leadership/evidence/m2-mixture-eval-20261231/README.md).

### One-row predictions

On M2 Pro, GoAI answered single-row requests 1,138–1,362× faster than
scikit-learn for least squares, Gaussian naive Bayes and 100-tree random
forests. A forest classifier took 1.88 µs instead of 2.53 ms on identical
trees. With other jobs running, the forest regressor ranged from 900× to
1,136×. Most of the gap is per-call overhead in Python. It falls to 9–42×
for these models when 512 rows share a call, where GoAI also uses more
threads. Nearest neighbors reached 59× and the RBF SVC 10×.
[All eleven models, limits and reproduction](internal/benchcompare/leadership/evidence/m2-online-20261231/README.md).

On identical 100-tree forests, the updated ARM64 traversal took
1.177 µs per classification call and 1.987 µs per regression call
with one row. The median paired speedups over scikit-learn were
2356× and 1418×, including Python dispatch overhead. At 512 rows
per call the ratios were 41.6× and 46.7×. On GoAI's separate
8192-row fixture at 12 workers, classification improved 1.56× and
regression 1.31× over the preceding GoAI build.
[Traversal comparisons, controls and reproduction](internal/benchcompare/leadership/evidence/m2-forest-walk-20261231/README.md).

### Batched return and advantage estimation

With one M2 Pro worker, computing discounted returns for 1024 steps
across 512 environments took 126.55 µs versus 3546.48 µs gathering
and scattering one trajectory at a time. GAE fell from 6555.89 to
271.85 µs. Both batch functions reused caller output buffers without
allocating. A separate GAE run took 296.29 µs in GoAI and 633.89 µs
in compiled Numba. Numba narrowly led on a single 65536-step trajectory.
[Time-major benchmarks, single-trajectory controls and accuracy](internal/benchcompare/leadership/evidence/m2-returns-20261231/README.md).

### Tabular Q-learning and SARSA

On M2 Pro at a 12-worker limit, policy extraction for 256 states and
1024 actions fell from 308.17 to 22.91 µs. A separate comparison took
23.06 µs in GoAI, 165.51 µs in NumPy and 85.58 µs in PyTorch. The
4096-state one-hot Q-learning episode fell from 780.79 to 92.53 µs
for 256 transitions. Episodes run sequentially.
[Table allocation, policies and online updates](internal/benchcompare/leadership/evidence/m2-tabular-20261231/README.md).

### K-means reassignment

On M2 Pro at a 12-worker limit, fitting 32 centers to 16384×32 data
took 22.91 ms in GoAI, 42.38 ms in scikit-learn Lloyd and 121.47 ms
in Elkan. With one worker sklearn Lloyd led on this case. All final
centers agreed to 1.1e-14. Two capped runs had different labels due to
scikit-learn's final reassignment.
[Timing logs, memory and capped-run inertia differences](internal/benchcompare/leadership/evidence/m2-lloyd-20261231/README.md).

Batched nearest-center selection and ordered parallel centroid sums
reduced the 12-worker median for 16384×32 with 32 centers from 22.47
to 13.17 ms on M2 Pro. In the separate comparison GoAI took 13.90 ms
against 38.77 ms for Lloyd and 53.57 ms for Elkan. GoAI led both
solvers on all ten fixtures at one and 12 workers. Two capped runs
still differed in final reassignment.
[Paired fits, memory costs and label comparisons](internal/benchcompare/leadership/evidence/m2-lloyd-tiles-20261231/README.md).

On M2 Pro, updating only changed assignments for sparse binary data
reduced the 2048×1024 fit with 32 centers from 60.39 to 5.75 ms on
one worker. At 12 workers, a separate comparison took 2.42 ms in
GoAI and 14.87 ms for scikit-learn Lloyd with prebuilt CSR input.
Weighted Lloyd led on one worker when given pre-grouped duplicate rows.
[Binary K-means timings, memory and capped assignments](internal/benchcompare/leadership/evidence/m2-lloyd-bits-20261231/README.md).

### DBSCAN neighborhood search

Streaming dense neighborhoods reduced allocation traffic on a 4096×8
Euclidean fit from 45.1 MB to 267 KB at 12 workers.
[Dense search and planar grid measurements](internal/benchcompare/leadership/evidence/m2-dbscan-20261231/README.md).

With packed radius filtering on M2 Pro, the single-worker mixed-density
fit took 6.67 ms against 24.58 ms for the fastest scikit-learn backend.
The noise case took 1.39 ms against 18.64 ms. Labels and core indices
matched for all 21 fixtures across four scikit-learn modes. The sparse
Manhattan filter traded extra index storage for faster fits.
[Radius filters, controls and reproduction](internal/benchcompare/leadership/evidence/m2-radius-20261231/README.md).

Exact binary DBSCAN reduced a single-worker 2048×512 Manhattan fit
on M2 Pro from 216.19 to 1.20 ms. A separate comparison took 1.16 ms
in GoAI and 7.51 ms using FAISS range search with scikit-learn cluster
expansion. Labels and core indices matched on eight binary workloads
at both worker limits.
[Binary radius search, controls and external measurements](internal/benchcompare/leadership/evidence/m2-dbscan-bits-20261231/README.md).

## 6. End-to-end training step — vs PyTorch

*M2 Pro, identical GPT geometry (vocab 4096, ctx 256, dim 512, 8 heads, 6
layers, seq 256, batch 1, f32). The objective is forward + mean cross-entropy +
backward. The full step adds F32 AdamW with lr=1e-3, betas=(0.9,0.999), eps=1e-8,
and weight decay 0.1. tok/s = seq / step time. torch 2.12.1 / Python 3.14.7;
companion `testdata/bench_gpt_train_torch.py`; torch median of 12.*

| Objective only | GoAI eager | GoAI `LossAndGrad` | PyTorch | Best gap |
|---|---:|---:|---:|---|
| CPU | 2,257 tok/s (simd) | portable fallback | torch-cpu 5,464 | torch 2.42× ahead |
| Apple GPU | 3,263 tok/s | **12,338 tok/s** | torch-mps 13,958 | torch-mps 1.131× ahead |
| Vulkan | 1,966 tok/s | portable fallback | — | MoltenVK; no torch Vulkan path |

A December 6 retest on the same M2 Pro geometry measured 18.38 ms for Metal `LossAndGrad`, down from 21.64 ms before parallel transfers. PyTorch 2.15 MPS took 28.72 ms with a host copy of the loss and all gradients, and 14.83 ms with gradients left on the GPU. The six campaign medians use the same next-token targets and a host synchronization at each step. [Benchmark protocol and parity](https://github.com/jxsl13/goai/pull/1372)

On the same M2 Pro GPT geometry, running the independent input and weight gradients concurrently reduced CPU objective time from 49.90 ms to 46.19 ms with eight workers. PyTorch 2.15 CPU measured 42.86 ms with eight threads. Six order-balanced campaigns excluded three warm-up steps per arm. The GoAI loss and all 77 parameter gradients matched byte for byte.

On M2 Pro, the CPU GPT AdamW session can reuse its temporary F32 buffers
between steps. On the geometry above, the median of eight alternating
campaigns fell from 54.51 ms to 51.80 ms and Go allocation traffic from
253.08 MB to 16.26 MB per step. The workspace holds at most 256 MiB until
the session closes. The session returns each loss in ordinary storage,
and the regression test checks retained losses and updated parameters
against the original path.

With eight Go workers and four Accelerate threads on the M2 Pro, reusing
temporary buffers and scheduling both matrix gradients concurrently
reduced the complete CPU AdamW step from **53.69 to 49.54 ms** on the
six-block geometry above. Go allocation traffic fell from about 248 MB
to 12 MB per step. PyTorch 2.15.0 with eight threads and fused CPU AdamW
took **47.84 ms**. All three used the same initial weights and rotating
batches across six fresh processes per implementation. The GoAI losses
matched bit for bit within each pair.

On the M2 Pro, reusing the F32 logit buffer for the cross-entropy gradient
reduced the isolated 256-by-32,768 loss and backward pair from **2.44 to
1.14 ms**. On a two-block GPT of width 256 with that vocabulary, the full
CPU AdamW step fell from **29.18 to 27.91 ms**. PyTorch 2.15.0's fused CPU
AdamW took 24.24 ms on the same initial weights and batches. The full-step
medians cover four fresh processes per implementation. GoAI produced
bit-identical losses and final parameters in each pair.

| Objective + F32 AdamW | GoAI host-state control | GoAI resident session | PyTorch | Verdict |
|---|---:|---:|---:|---|
| Apple GPU | 9,081 tok/s | **16,485 tok/s** (15.530 ms) | torch-mps 9,889 tok/s (25.888 ms) | **GoAI 1.667×** |

On December 10, a separate FP32 GPT with a 32,768-token vocabulary, sequence
length 256, width 256, four heads and two blocks took **7.499 ms per complete
Metal AdamW step**, down from 8.124 ms. Compiled MLX 0.32.5 took 7.670 ms on
the same M2 Pro, weights and repeated 256-token batch. Each median covers 72
warm steps across six fresh processes with host-synchronized loss. GoAI
applies weight decay to every embedding row but skips reading and writing
its zero moment buffers until that row first receives a gradient. In a separate
272-step run with rotating batches, once every row had appeared, GoAI took
8.159 ms versus 8.185 ms before the change.

With eight blocks at the same width, sequence length and vocabulary, keeping
Q/K/V weights and their AdamW state packed reduced the M2 Pro training step
from **15.810 to 15.327 ms**. Compiled MLX 0.32.5 took **12.202 ms**. These
are medians over steps 128–271 from six fresh processes per implementation,
with rotating 256-token batches, learning rate 1e-5 and full vocabulary
coverage. All 101 parameters and both moment buffers matched the previous
GoAI layout bit for bit at steps 1, 16, 128 and 272 at learning rates 1e-5
and 1e-3.

With FFN width 768 and the same eight-block training protocol, using the
packed projection reduced the complete step from **15.317 to 14.823 ms**.
Compiled MLX 0.32.5 took **11.625 ms**. In the additional shape sweep,
packing reduced median step time in all 32 paired runs with six to eight
blocks, including odd FFN widths. These M2 Pro sessions now use packed QKV
for FFN widths 256 through 2,048 at the previously tested attention geometry.

For the eight-block model with 128-token sequences and FFN width 1024, the
packed projections and compact token gradients reduced the complete step
from **12.737 to 11.671 ms**. Compiled MLX 0.32.5 measured **9.146 ms**.
The median covers steps 256–319 in six fresh processes per implementation,
after the rotating batches had visited every one of the 32,768 vocabulary
rows. All six paired GoAI processes improved.

With two blocks and the same 128-token batches, using compact token
gradients with separate Q/K/V projections reduced the M2 Pro step from
**6.837 to 6.126 ms** after full vocabulary coverage. Compiled MLX 0.32.5
took **5.805 ms**. Earlier in the same sessions (steps 4–31), the medians
were 6.798 ms, 5.562 ms and 5.831 ms respectively. All 320 GoAI losses
matched the previous implementation in each of six process pairs.

The original Metal objective captures token/position embedding, six causal
transformer blocks, final norm, mean cross-entropy, and every parameter gradient
in one cached MPSGraph. Its public `LossAndGrad` API still materializes all 77
gradients, by contract. `GPT.NewAdamWSession` adds the stateful boundary: Metal
uploads parameters once, retains parameters, gradients, and F32 AdamW moments,
encodes the objective and 77 in-place updates into one command buffer per step,
and returns only the scalar loss until explicit `Sync` or `Close`.

Three order-alternated count-seven M2 campaigns measured 1.819× paired median
speedup over the exact fused-objective + host-F32-AdamW control, with all 21
aligned pairs winning and a 1.783× floor. Multi-step parity, checkpoint sync,
stale-host isolation, idempotent close, and use-after-close rejection pass. Raw
evidence is in
`internal/benchcompare/leadership/evidence/m2-metal-gpt-adamw-session-20260824/`.

This section also corrects the prior torch companion: it had enabled attention
bias and evaluated the same pre-attention LayerNorm three times for Q/K/V, while
GoAI has no attention bias and shares one normalized input. The old 12,904 tok/s
torch-mps row was therefore not the same model. The corrected objective is
13,958 tok/s; the materialized-gradient API remains 1.131× behind, while the
matched full AdamW step now leads.

On M2 Pro with 256-token batches, width 256 and a 32,768-token vocabulary,
deferring unused token-embedding updates reduced the complete Metal AdamW
step from **15.25 to 14.02 ms** for the eight-block GPT and from **8.13 to
7.10 ms** for the two-block GPT. Compiled
MLX 0.32.5 took 12.20 and 8.61 ms, respectively. These are medians after
full vocabulary coverage from three fresh processes per implementation.
The deferred kernel uses precise Metal arithmetic for token embeddings.
It periodically catches up unused rows and fully materializes them on Sync.

The remaining CPU gap is specific: GoAI's f32 GEMM matches torch's
Accelerate/AMX (§4), but the portable objective runs separate attention and
backward kernels while PyTorch fuses scaled-dot-product attention and autograd.

## 7. Vision models — forward and training vs PyTorch

*M2 Pro, a ViT (807,306 params: patch 4, dim 128, depth 4, heads 4) and a small
CNN (1,562 params: two 3×3 conv stages → global-avg-pool → head) at 32×32×3,
batch 8, f32. img/s = batch / step time. Forward-only and a full training step
(forward + cross-entropy + backward, no optimizer). GoAI: `internal/benchcompare`
BenchmarkViT*/CNN* (`GOEXPERIMENT=simd` cpu, Metal, Vulkan). torch 2.12.1,
companion `testdata/bench_vision_torch.py`; both models carry the identical
807,306 / 1,562 params — the fairness anchor. T884.*

| img/s | GoAI cpu | GoAI Metal | torch-cpu | torch-mps |
|---|---:|---:|---:|---:|
| ViT forward | 1,371 | 602 | 2,034 | **4,352** |
| ViT train | 472 | 169 | 652 | **1,592** |
| CNN forward | 8,701 | 7,375 | 25,744 | 17,832 |
| CNN train | 2,618 | 1,083 | 9,453 | 6,017 |

The whole-objective and full-optimizer boundary is a newer, separately pinned
cell. It uses identical F32 AdamW semantics on the same ViT geometry:

| ViT objective + F32 AdamW | GoAI host-state control | GoAI resident session | torch-mps | Verdict |
|---|---:|---:|---:|---|
| Apple GPU | 1,425.69 img/s (5.611 ms) | **1,829.55 img/s (4.373 ms)** | 875.49 img/s (9.138 ms) | **GoAI 2.090x** |

The legacy eager rows above remain behind torch, but the resident full step now
leads its matched torch-mps cell:

- **ViT progressed from batch fusion to a complete graph and resident optimizer.**
  T908 packed projection GEMMs, the batch-axis `OpMHA` work removed per-image
  attention dispatch, and the cached backward graph removed B native backward
  submissions. The complete objective now captures patch projection, all four
  encoder blocks, classifier, cross-entropy, and every parameter gradient in one
  MPSGraph. `ViT.NewAdamWSession` retains parameters, gradients, and F32 moments,
  then encodes all 56 AdamW updates on the same command buffer. Three
  order-alternated count-seven campaigns measure 1.269x paired median speedup
  over the exact materialized control with a 1.216x floor; multi-step parity,
  checkpoint sync, stale-host isolation, and lifetime tests pass. Evidence:
  `internal/benchcompare/leadership/evidence/m2-metal-vit-adamw-session-20260824/`.

### WAV preprocessing on M2 Pro

Decoding 30 seconds of stereo 24-bit PCM at 16 kHz fell from 2521 to
165 µs on one worker in a longer repeat. In a separate comparison
GoAI took 165 µs, or 78 µs with a reused destination, versus 7514 µs
for SciPy and NumPy. The equivalent SciPy pipeline matched all samples.
[WAV formats, downmixing, resampling and allocation costs](internal/benchcompare/leadership/evidence/m2-wav-20270101/README.md).

### CPU image preprocessing on M2 Pro

Converting a 1280×720 opaque RGBA image to three float32 planes took
0.386 ms with 12 Go workers versus 1.113 ms in NumPy. Bicubic resizing
to packed 224×224 RGB took 1.003 ms versus 4.234 ms in Pillow. With
one Go worker, NumPy and Pillow led on this input. The six external
comparisons matched every output value.
[Single-worker and parallel timings, fixtures and reproduction](internal/benchcompare/leadership/evidence/m2-vision-preprocessing-20261230/README.md).

With ARM64 vector filtering, the same opaque RGBA resize took 2.109 ms
on one Go worker and 0.495 ms on 12. Pillow took 4.624 and 4.249 ms
with its default settings. Gray and straight-alpha inputs also matched
Pillow byte for byte and ran faster at both worker counts.
[Resampling measurements and reproduction](internal/benchcompare/leadership/evidence/m2-resample-20261230/README.md).

With ARM64 vector conversion, one Go worker produced float32 planes from
720p RGBA in 0.499 ms and grayscale in 0.425 ms. NumPy took 1.205 and
0.631 ms. Normalizing a transposed float32 image to a contiguous output
took 0.915 ms versus 2.608 ms in NumPy. The float64 crop was close at
1.211 versus 1.239 ms.
[Normalization comparisons, memory costs and reproduction](internal/benchcompare/leadership/evidence/m2-vision-planes-20261230/README.md).

On ARM64, 720p straight-alpha NRGBA conversion to float32 planes fell
from 2.368 to 0.653 ms with one worker and from 0.560 to 0.321 ms with
12. In a separate run, GoAI took 0.595 and 0.272 ms versus 12.801 and
13.348 ms for a NumPy lookup with identical output.
[NRGBA results and reproduction](internal/benchcompare/leadership/evidence/m2-nrgba-20261231/README.md).

### ViT inference graph on M2 Pro

The default Metal build can run an eligible batched ViT forward in one
cached graph. For a four-layer, 128-wide classifier with a 4×4 patch, eight
32×32 RGB inputs took 1.244 ms, down from 1.450 ms across six paired
campaigns. The maximum absolute logit difference was 4×10⁻⁷. The 1×32,
2×64, and 2×96 controls also improved. In a separate same-weight run on
the 8×32 shape, GoAI took 1.230 ms and compiled MLX took 1.120 ms with
host-visible logits.

For a twelve-block, 192-wide patch-16 ViT with 224×224 inputs, the default
Metal build now uses the inference graph and parallel uploads for the large
parameter set. On the M2 Pro, one image took 3.947 ms, down from 6.420 ms,
and four images took 6.031 ms, down from 9.141 ms. The full logits matched
across the compared GoAI builds. In a separate same-weight run compiled
MLX took 2.478 ms for one image and 4.857 ms for four with host outputs.
GoAI took 4.259 ms and 6.036 ms in that run.

`ViT.NewInferenceSession` captures the model's F32 weights for repeated
fixed-batch forwards. On the M2 Pro, the resident Metal session reduced the
one-image 224×224 forward from 3.957 ms to 2.564 ms, with identical logits.
In a separate same-weight run with host outputs, four images took 4.673 ms
in GoAI and 4.852 ms in compiled MLX. MLX took 2.555 ms for one image
versus 3.140 ms for GoAI in that run.

For batches of two through four on the width-192, 224×224 patch-16
resident session, the last block computes attention outputs only for the
class token on Apple Silicon. In a paired M2 Pro run of the 12-block
F32 model, two images took 3.484 ms, three took 3.968 ms, and four took
4.481 ms, down from 3.677 ms, 4.112 ms, and 4.674 ms respectively. The
maximum absolute logit difference was 5×10⁻⁷. The one-image control
took about 2.35 ms in both builds.

For small host-resident F32 models on Apple Silicon, the Metal backend
selects CPU execution below separate forward and training work limits.
In paired M2 Pro runs with the default Go toolchain build, a width-32,
two-block ViT with one 16×16 RGB input took 0.146 ms for forward and
0.456 ms for loss and gradients, down from 0.868 ms and 1.430 ms.
Forward latency improved across the four tested shapes routed to the CPU.
The eight-image, width-128 forward control stayed near 1.22 ms. Logits,
loss, and individual parameter gradients agreed within the tested F32
tolerance of 1×10⁻⁵ absolute and 3×10⁻⁴ relative.

### CNN graph on M2 Pro

`CNN.Forward` can submit the full inference graph to Metal in one command
buffer. `CNN.LossAndGrad` submits the objective and returns the scalar loss
and every parameter gradient in `Params` order. The training measurement
includes the forward pass, mean cross-entropy, backward pass, and materialized
outputs. The optimizer runs separately.

| Batch of eight, ms | GoAI eager Metal | GoAI Metal graph | PyTorch CPU | PyTorch MPS host output | PyTorch MPS resident |
|---|---:|---:|---:|---:|---:|
| Forward | 0.921 | 0.387 | 0.392 | 0.436 | 0.431 |
| Loss and gradients | 5.716 | 0.686 | 1.049 | 1.973 | 0.908 |

Measurements use the same CNN geometry above, Go 1.27.4 with SIMD, PyTorch
2.15.0, and six order-varied campaigns of 96 synchronized samples per arm.
Entries are medians of the campaign medians. PyTorch MPS host output keeps its
inputs resident and reads the logits or loss and gradients back after each
step. The separate MLX 0.32.5 comparison measured 0.431 ms for compiled forward
and 0.541 ms for compiled loss and gradients with host copies. GoAI measured
0.388 ms and 0.685 ms in that campaign.

On the M2 Pro CPU, bounded F32 convolution backward now uses Accelerate
DGEMM for the two matrix products and retains float64 accumulation. The
two-stage CNN training objective improved from 1.795 to 1.722 ms across ten
alternating campaigns. Six eligible standalone convolution shapes, covering
3×3 and 5×5 kernels and strides one and two, improved by 1.11× to 2.42×. Smaller
shapes use the portable kernel.

Metal now vectorizes the magnitude check for large CNN inputs and gradients
in the default build. On the M2 Pro, four 224×224 images took 0.529 ms for
forward and 1.256 ms for loss and gradients, down from 0.869 ms and 1.597 ms
across eight alternating campaigns. With the same F32 inputs and weights,
compiled MLX 0.32.5 took 1.102 ms for forward and 3.055 ms for loss and
gradients with host copies. The maximum relative L2 difference across
parameter gradients was 1.18×10⁻⁶.

`CNN.LossAndGrad` omits the unused first-convolution image gradient on CPU.
The M2 Pro also uses Accelerate for the remaining weight product when the
first layer has eight to fifteen filters and enough output rows. Across
eight alternating campaigns, the full step for eight 32×32 images went
from 1.787 ms to 1.451 ms with SIMD and from 1.867 ms to 1.716 ms in the
pure-Go build. Returned losses and parameter gradients were bit-identical.
An image tensor that also serves as a trainable parameter receives its full
gradient.

For small host-resident CNN inputs on Apple Silicon, Metal dispatch can
select CPU execution when the estimated work fits below the measured
submission crossover. On M2 Pro, the default build's one-image 16×16
objective took 0.134 ms, down from 0.565 ms, and the forward took 0.049 ms,
down from 0.377 ms. With identical F32 inputs and weights, compiled MLX took
0.579 ms for loss and host gradients versus 0.135 ms for GoAI's routed CPU
path. The maximum relative L2 difference in parameter gradients was
1.10×10⁻⁷. The 8×32 and 4×224 controls kept Metal execution.

## 8. Speculative and assisted decoding — measured on real trained models

*M2 Pro, in-repo-trained char-level models (the schemes' value depends on
acceptance rates, so they are measured on genuinely trained models, not
random weights). Source: docs/benchmarking.md §T434–T455.*

| Scheme | Acceptance | Lossless | Speedup |
|---|---:|:---:|---:|
| Medusa chain (3 trained heads, drafting folded into the verify pass) | 97% | no (typical acceptance) | **3.08×** |
| Prompt-lookup (n-gram, no draft model) | 15% | yes | **1.80×** |
| Draft-model speculative (1-layer draft) | 81% | yes | 1.12× (dispatch-bound; pays on large targets) |
| Self-Extend (4× the trained context, no fine-tuning) | — | — | holds CE 0.52 where plain attention degrades to 1.49 |
| Prompt-prefix reuse (`PrefillAppend`, 96 shared + 8 new tokens) | — | bit-exact | **7.13×** prefill latency |

These are GoAI-internal A/B numbers (scheme on vs off, same model, same
hardware) — the cross-engine comparison of speculative stacks is a separate,
unmeasured axis. Lesson worth the table: on a dispatch-bound decoder the
*round cost*, not the acceptance rate, decides the win — free-drafting
schemes (Medusa, prompt-lookup) pay off where a draft *model* does not.

### Watermark detection — vs Transformers

Time to score 512 tokens on one M2 Pro thread:

| Vocabulary | Transformers 5.14.1 | GoAI, default lists | GoAI, hashed lists |
|---:|---:|---:|---:|
| 32,000 | 54.1 ms | 17.0 ms | 1.47 µs |
| 128,256 | 208.9 ms | 67.2 ms | 1.44 µs |

Hashed lists (`nlp.WithWatermarkHashedLists`) test a token directly instead of
shuffling the vocabulary, so most of the 36,800× and 145,000× ratios is the
algorithm. The text must have been marked with the same option.
[Method, ranges and limits](internal/benchcompare/leadership/evidence/m2-watermark-20270101/README.md).

## 9. File-format loading — GGUF and safetensors

*M2 Pro, macOS 26.5.1, warm page cache, full eager materialization. GoAI at this
change; gguf-py 0.19.0 + NumPy 2.5.1 + Python 3.14.7. Ten paired model runs for
the internal A/B; six fresh, order-alternating sessions for the incumbent race.*

GoAI now maps a regular GGUF file read-only, parses its data section directly from
that mapping, and unmaps only after all returned F32 tensors own independent
storage. Unsupported files and platforms retain the byte-identical buffered path.

| Full GGUF load | Buffered GoAI control | GoAI mmap | Effect |
|---|---:|---:|---:|
| TinyLlama-1.1B Q4_K_M, 638 MiB | 182.00 ms | **97.12 ms** | **1.87× faster**, −46.64% (`p=0.000`, n=10) |
| Heap bytes/op | 4.735 GiB | **4.113 GiB** | **−13.14%** (about 668 MB/op) |

On the shared deterministic 64 MiB F32 fixture, with both readers copying every
tensor out of their mappings, GoAI's six-session median is **3.04 ms** versus
**6.22 ms** for gguf-py: **2.05× faster** at matched eager semantics. Tensor values
remain cross-checked against the fixture pattern; mapped-vs-buffered output is
exact in the Go test suite. Raw samples and commands are retained under
`internal/benchcompare/leadership/evidence/m2-gguf-readfile-mmap-20260817`.

**Quantized raw open.** The inference-oriented path keeps Q-block weights encoded.
`OpenRaw` now retains read-only mapped tensor views instead of copying the entire
encoded section into Go heap. The strict consumer cell copies every encoded tensor
before closing, so it includes complete payload access.

| TinyLlama-1.1B Q4_K_M raw load | Buffered GoAI | GoAI mmap | gguf-py 0.19.0 mmap | Verdict |
|---|---:|---:|---:|---|
| Open mapped views | 78.824 ms | **8.860 ms** | 789.996 ms | GoAI **8.90×** internal; **89.17×** vs gguf-py |
| Open + copy all encoded tensors | 113.81 ms | **72.72 ms** | 862.237 ms | GoAI **1.57×** internal; **11.86×** vs gguf-py |
| Heap bytes/op | 652.25 MiB | **15.07 MiB** | — | **−97.69%** |

These are warm-page-cache medians from ten fresh processes per arm on the same M2
Pro and same 668,788,096-byte file. The open row is startup/API latency, not disk
throughput. The explicit handle must remain open while any tensor view is used.
Evidence: `internal/benchcompare/leadership/evidence/m2-gguf-openraw-mmap-20260821`.

**Qwen4-35B-A3B Q4_K_M, three shards (December 9, 2026).** On an Apple M2 Pro, GoAI
(`833c13d08`, Go 1.27.5) opened the mapped model and indexed its 882 tensors in
15.302 ms. The mapped C++ reader from llama.cpp b13120 took 19.170 ms (1.25× the
GoAI latency). Both consumed identical model metadata, tokenizer arrays and tensor
descriptors. The file-based C++ control returns descriptors without payload views.

| Native reader | Open and index | Open through canonical digests |
|---|---:|---:|
| GoAI `gguf.OpenRawModel` | 15.302 ms | 24.948 ms |
| llama.cpp `gguf_init_from_buffer` on mmap | 19.170 ms | 32.915 ms |
| llama.cpp `gguf_init_from_file` header control | 42.722 ms | 56.466 ms |

Each native median uses 12 fresh processes with warm headers. In a separate
eight-block comparison on the same files, GoAI took 14.668 ms to open and 23.643 ms
through digest. Python's `gguf.GGUFReader` 0.19.0 took 4,133.697 ms and
4,234.109 ms respectively. The 32.89 GB of encoded weights remained on file-backed
storage. Cold payload reads, GPU upload and inference are outside the timed interval.
[Raw timings, input hashes, drivers and reproduction](internal/benchcompare/leadership/evidence/m2-gguf-sharded-readers-20261209/README.md).

**Safetensors single-tensor loading.** On the same M2 Pro, GoAI now validates one selected entry
and reads common little-endian dtypes directly into final tensor storage. The old path allocated
the payload, rebuilt a synthetic one-tensor container, parsed it again, and copied the payload a
second time. Ten fresh-process pairs reverse execution order on every pair; both engines eagerly
materialize the same deterministic F32 tensor.

| Safetensors workload | GoAI | safetensors 0.8.0 | Effect |
|---|---:|---:|---:|
| One 4 MiB tensor from a 64 MiB file | **0.2825 ms** | 0.4195 ms | **GoAI 1.48× faster** |
| Full 64 MiB / 16 tensors | 5.670 ms | 5.675 ms | parity |

The internal A/B is 614,468 to 280,561 ns/op (**2.19×**, -54.34%), with heap traffic falling
12,602,318 to 4,200,899 B/op (-66.67%). A transient mmap was implemented but rejected: its
347,943 ns median was 31.18% slower than direct `ReadAt` at 265,247 ns. Evidence and the exact
contract live under `internal/benchcompare/leadership/evidence/m2-safetensors-loadtensor-direct-20260817`.

## 10. Correctness parity — the benchmark behind every benchmark

Speed claims are only meaningful if both sides compute the same thing.
Every GoAI number above sits on mechanically enforced parity gates
(§V1/§V3/§V16): forward and backward validated against PyTorch goldens (f64
rtol ≈1e-12), 31 Hugging Face architectures anchored at ≈1e-8 against the
transformers reference, BPE tokenization bit-exact against tiktoken's own
test vectors, GGUF quantized decode f32-exact against gguf-py for **every**
ggml quant type, and llama.cpp itself loading and byte-identically decoding
GoAI-written GGUF files. A speed win that changes outputs is a bug, not a
result — the quantized-decode quality gates (teacher-forced agreement ≥97%)
are recorded next to the speed tables in the log.

---

## Where GoAI loses today

Kept current and prominent on purpose (measurement discipline §V22 — an
honestly documented deficit with a root cause is a deliverable):

| Deficit | Size | Diagnosed cause | Lever |
|---|---|---|---|
| GPU prefill vs vLLM (RTX 3060) | 1.9× | fused FlashAttention + zero-overhead scheduling on their side; ours is cuBLAS-batched attention | fused-attention prefill (worker roadmap FRONT A) |
| Serving decode throughput vs vLLM (matched precision) | 1.1–1.4× | ≈18× CAPABILITY gap CLOSED (paged KV + admit/evict continuous batching + graph-captured f16-KV GQA decode), but at matched f32-accumulate precision vLLM's decode kernels are still 1.1–1.4× faster on this RTX 3060 (FlashAttention + GEMM scheduling); GoAI only reaches parity via its GeForce f16-accumulate trade (§1) | fused FlashAttention/FlashDecoding kernel (shared with the prefill lever) |
| Same-class Q4 decode vs llama.cpp Q4_K_M | 1.19–1.27× | their iterative quant encoder + fused attention | Q4_K encoder quality + attention fusion |
| Apple-GPU f32 matmul | 4 of 67 measured comparisons still favor an incumbent | Small latency gaps depend on shape and synchronization | [All shapes, timing boundaries and results](internal/benchcompare/leadership/evidence/m2-dense-matmul-20261203/README.md) |
| GPT objective vs torch-mps with GPU-resident gradients (Apple GPU) | PyTorch 1.24× | GoAI `LossAndGrad` returns 77 host-visible gradients | GoAI leads 1.56× when both return host gradients. The separate resident AdamW comparison is in §6. |
| Training step vs torch-cpu | 2.24× | GEMM is at AMX parity, but torch fuses SDPA attention + autograd backward; GoAI runs separate NEON kernels | fused-attention/backward CPU kernels |
| Eager ViT tape training vs torch-mps (Apple GPU) | ≈9.4× | the legacy compositional API materializes an op-by-op tape | complete `LossAndGrad` plus resident `ViTAdamWSession` closes the full-step boundary and leads torch-mps 2.090×; retain the eager row as a distinct API cell |
| AMD EPYC CPU decode vs llama.cpp | On EPYC 9V45 with one worker and 16 cached tokens, the earlier grouped-query build reached 30.35 tokens/s and llama.cpp 42.37 | The latest matched x86 run used Xeon 6975P-C. A current EPYC comparison remains open. | [EPYC comparison and build revision](internal/benchcompare/leadership/evidence/cpu-grouped-decode-20261204/README.md#earlier-amd-epyc-run) |
| Long-cache TinyLlama CPU decode vs llama.cpp | At 128 cached tokens on eight M2 Pro workers, the combined Go decoder reached 127.04 tokens/s and llama.cpp 139.71. The 512-token ordering changed between campaigns. Both favored Go at 1,024 tokens. | The packed Go decoder retains an additional float64 copy of float32 KV data. All logits are returned on the host. | [Matched timings and memory](internal/benchcompare/leadership/evidence/cpu-cache-handoff-20261204/README.md) |
| CPU grouped-query decode vs PyTorch fused SDPA | With 2,048 keys on one M2 Pro worker, ordinary GoAI took 1.256 ms, native GoAI 0.446 ms and PyTorch 0.341 ms | Both GoAI paths accumulate in float64 | [Matched public CPU calls](internal/benchcompare/leadership/evidence/blas-grouped-decode-20261204/README.md) |
| Apple production decode vs llama.cpp | 1.043× at matched f32 KV; **1.096×** at shipping f16 KV after the opt-in cache path | the f16-cache capability gap is closed; K-quant projection and whole-step scheduling/fusion remain | persistent command/graph execution plus measured quantized decode fusion |

## Not yet measured — booked benchmark tasks

Comparisons this file deliberately does **not** claim yet; each is booked as
a spec task you can find with `spectackle call find '{"q":"...","scope":"task"}'`:

| Axis | Incumbent | Task |
|---|---|---|
| SGLang datapoint beside vLLM (installs on the worker box, never measured) | SGLang | T888 |

Reinforcement learning and probabilistic methods are currently out of perf
scope: GoAI's RL agents are canonical reference implementations validated on
convergence, and no incumbent comparison is claimed for them.

## Method — how these numbers are made

The full rules live in [`docs/benchmarking.md`](docs/benchmarking.md); the
non-negotiables (§V22, §C3):

1. **Same machine, same data, same weights** — incumbents run on the exact
   hardware and inputs GoAI runs on; identical GGUF files where applicable.
2. **Warm-up excluded, repeats reported** — medians of repeated runs;
   variance shown where it is material (error bars in the tables above).
3. **Real workloads over micro-ops** — end-to-end forwards, decode loops and
   fits; isolated kernel wins that do not move the real workload are
   recorded as non-levers.
4. **A/B on the same session** — before/after comparisons never cross a
   machine, thermal state or build config silently.
5. **Losses are published** with root causes, and "X is the bottleneck" is
   itself a measured claim.
6. **Correctness gates every speed number** — parity suites, golden tests
   and end-to-end generation checks run beside the timers.

## Reproduce

| Table | Command(s) |
|---|---|
| Python bench venv (incumbents) | `python3 -m venv .venv && .venv/bin/pip install -r testdata/requirements-bench.txt` (versions pinned per §V13) |
| Comparison matrix + Python side (M2) | `make bench-compare bench-python`, render with `go run ./internal/benchcompare/rendertables` |
| CPU f32 campaign | `GOEXPERIMENT=simd make bench-compare` |
| CUDA decode scoreboard (worker) | `go test -tags cuda -run TestCUDAQ4KGraphDecodeSweep ./backend/cuda/` |
| llama.cpp side (worker) | `scripts/bench-llamacpp.sh <model.gguf>` |
| vLLM side (worker) | uv venv + env flags as documented in docs/benchmarking.md ("Three-way head-to-head") |
| Apple toy head-to-head | `go run ./internal/benchcompare/exportgguf` + `llama-bench`, per docs/benchmarking.md §T607 |
| Apple Metal per-encoder attribution | `TINYLLAMA_GGUF=/path/model.gguf go run ./internal/benchcompare/metalcounters -package ./internal/benchcompare -benchmark '^BenchmarkProdMetalProfiledDecodeGGUF$' -iterations 1 -buffers-per-iteration 1 -stage-profile -require-exclusive-gpu-window` |
| Apple production head-to-head and external shader attribution | commands and immutable pins in `internal/benchcompare/leadership/evidence/m2-llamacpp-attribution-20260817/README.md` |
| Classical ML vs scikit-learn | `make bench-classic-python` (GoAI + scikit-learn 1.9.0 on the same CSV; §5, T881) |
| BPE tokenizer vs tiktoken | `go test ./nlp -run '^$' -bench BenchmarkGPT2` + `.venv/bin/python internal/benchcompare/tokenizer_compare.py` (§3, T882) |
| GPT training step vs torch | `make bench-gpt-train-python` (add `--adamw` for the full step) + `BenchmarkGPTTrainingStep`, `BenchmarkGPTLossAndGrad`, and `BenchmarkGPTAdamWSession` (§6, T883) |
| ViT training step vs torch | `make bench-vision-python` plus `.venv/bin/python testdata/bench_vision_torch.py --adamw`, `BenchmarkViTAdamWSession`, and `BenchmarkViTAdamWSessionPaired` (§7, T884) |
| GEMM AMX head-to-head | `GOEXPERIMENT=simd go test ./backend/cpu -run '^$' -bench GEMM -benchtime 10x` |

## Further reading

- [`docs/benchmarking.md`](docs/benchmarking.md) — the running log: every
  optimization rung, regression policy, and the measurement lessons.
- Hoefler & Belli, *Scientific Benchmarking of Parallel Computing Systems*
  (SC '15) — the variance/warm-up/honest-reporting canon these rules follow.
- Georges, Buytaert & Eeckhout, *Statistically Rigorous Java Performance
  Evaluation* (OOPSLA '07) — why repeated runs with variance beat single
  numbers.
- Contracts `PERF-002` (a bottleneck attribution is measured, not assumed)
  and `BUILD-004` (the significance threshold) in the `.spectackle/` bundle —
  the in-repo law behind the method.
