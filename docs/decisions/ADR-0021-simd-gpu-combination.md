# ADR-0021: SIMD + GPU combination — configurable split, overlap, heterogeneous

Date: 2026-07-14 · Status: accepted (revised same day per user directive C23/C24; prefill revised 2026-12-24, #2434) · §T629

## Context

Can CPU SIMD (the amd64 archsimd kernels) and a GPU backend (metal / vulkan /
cuda) be combined to push inference throughput past either alone? Three distinct
"combinations" get conflated; they have very different payoffs here.

## Decision

**1. Op-level co-execution (split one op across CPU-SIMD and GPU) — CONFIGURABLE,
off by default (C23).** Splitting a single matmul so the CPU computes some rows
while the GPU computes the rest is what llama.cpp does — but only because the
model does not fit in VRAM. In GoAI's regime *on a device that fits in VRAM* the
CPU delivers ≈40–80 GFLOP/s (SIMD) against the GPU's ≈400–1400, so the CPU's
share of a split op is ≈5 % while it adds a transfer + synchronization barrier at
the split boundary — a net loss (ADR-0008 / §C3, per-op offload of memory-bound
work fails the transfer ≫ compute gate). So the split stays **off by default**.

But per user directive (C23) the *mechanism* is required and configurable — and
it has one legitimate use where it is not about speed at all: **the low-VRAM case
(C24)**. On a device whose VRAM cannot hold the model, offloading the overflow
layers to CPU-SIMD is what makes the model *runnable* — slower than an
all-in-VRAM device, but functional instead of failing. That is the llama.cpp
rationale, and it is a first-class GoAI goal (C24). So: a configurable per-op /
per-layer backend split (T630), off by default, auto-engaged when the model
exceeds VRAM (T631) or when explicitly measured beneficial.

**Update, December 24, 2026 (#2434).** The estimate above does not hold for
prefill on Apple silicon. The matrix units of the M2 Pro take a quarter of the
feed-forward gate and up channels in less time than the GPU needs for the rest,
and unified memory removes the transfer. The isolated pair runs 1.30 times as
fast and keeps that through ten minutes of load. Whole prompts reach their first
token 1.07 to 1.09 times as fast. The split therefore ships as an option for
prompt batches of at least 512 rows, `gpu.WithMetalCPUPrefill` and
`gollama --cpu-prefill`. It stays off by default, because the CPU sums in
float32 and logits change slightly. Decode stays on the GPU: it is limited by
the memory bandwidth that both processors share. See
[the serving notes](../perf-notes-serving.md#sharing-long-prompt-batches-with-the-cpu-december-24-2026).

**2. Pipeline overlap (CPU-SIMD host work ∥ GPU forward) — the clean lever.**
The decode loop (`gpu.Decoder.Generate`) is currently serial: GPU `Step` →
CPU `SampleWithHistory` → next `Step`. The GPU idles while the CPU samples and
vice-versa. The host-side work (penalties, the truncation samplers, KV
bookkeeping) is CPU-SIMD-eligible and could overlap the *next* step's GPU
forward (§T614 already overlaps command-buffer encoding this way).

Measured host cost per token (`BenchmarkSampleWithHistoryRealistic`,
temp+top-k+top-p+repeat-penalty, V=50257): **≈0.61 ms** — against a ≈4 ms GPU
decode step, so the overlap ceiling is ≈13 %. Real but modest. (This number is
only trustworthy *after* §T629 fixed a quadratic-selection bug that had inflated
it to 7.5 ms — see below; before the fix the host work would have *dominated*
the step and the whole overlap analysis would have been wrong.)

**CONFIRMED by a real instrumented metal decode (§T644,
`nlp/gpu/hostdevice_split_test.go`):** on a D512/h8/kv2/6L/vocab-32k model,
per-token host `SampleWithHistory` ≈ 0.56–1.3 ms vs device `Step` ≈ 3.45–5.8 ms
→ **host fraction ≈ 14–18 %** (absolute times vary with machine load; the ratio
is the signal). So the composed estimate holds. **Verdict: decode-overlap is LOW
priority** — the ceiling is ~16–22 %, but it is *not* fully realizable because of
a hard serial dependency (sampling needs this step's logits; the next `Step`
needs the sampled token), the easy host/GPU overlap is already shipped (§T614
async-encodes step N+1), tHost is already minimized (§T626–628 made sampling
10×/6×/2.9× faster), and larger models push the host fraction *down*. The
higher-potential heterogeneous lever stays CPU-draft/GPU-target speculative
decoding (3); low-VRAM offload (C24) is a separate functionality goal, so the
§T630 routing mechanism is justified by that, not by decode-overlap.

**Update, December 23, 2026 (#2428).** The dependency on the sampled token exists
only while selection and embedding run on the host. For a lone greedy stream the
GPU now selects the token and decodes its embedding row itself, so step N+1 is
committed before step N ends. The idle time between two steps fell from about
0.5 ms to 1–2 µs. The gain is what the ranking above predicts: 10 % on a
4.7 ms step (Qwen3.5-0.8B) and 2 % on an 18 ms step (4B models). Host sampling,
grammars and several streams keep the staged path. See
[the serving notes](../perf-notes-serving.md#early-submission-of-greedy-steps-december-23-2026).

**3. Heterogeneous speculative decoding (CPU-SIMD draft ∥ GPU target) — the
highest-potential lever.** This is the one place SIMD + GPU genuinely multiply: a
small draft model runs on the fast CPU-SIMD path proposing k tokens while the
GPU target verifies them in one batched pass. Draft cost is the lever
(§T434/§T446), and a CPU draft costs the GPU nothing — true different-device
co-execution. `gpu.SpeculativeGenerate` exists but runs draft and target on
the same backend today.

## Consequence

The configurable per-op/per-layer split (1) is built as a mechanism (T630), off
by default, whose default use is low-VRAM offload (T631, C24) rather than speed.
Overlap (2) and heterogeneous spec-decoding (3) are measurement-gated follow-ups:
instrument the real decode loop for the host/device split per backend, then build
whichever the data favors — overlap for a large host gap, CPU-draft/GPU-target
for a GPU-bound step with a cheap draft. No heterogeneous executor is built
speculatively (the §V22 discipline: measure the floor before the rewrite). All of
this serves C25: on billions of devices, both the last-percent single-backend
speed *and* the ability to run at all on low-VRAM hardware compound globally.

## M2 Pro channel split for Qwen3.5 prefill

Qwen3.5-9B Q4_K_M processes 512 prompt rows with width 4,096 and
12,288 hidden channels. Measure the first dense FFN on the 19-core M2 Pro
with the checkpoint's Q4_K gate and up weights and Q6_K down weights.
For the Metal reference, use the decoder's fused mapped FFN. It narrows
the input, expands gate and up into adjacent column bands, runs one
half-input GEMM, applies SwiGLU, projects down and adds the residual.

Give AMX the last 1,792, 2,432 or 3,072 channels of **both** gate and up.
Use the same mapped GGUF rows for the CPU half-panel packer and the GPU.
Allocate CPU outputs before timing. Submit Metal first, then pack the
shared input and run both AMX projections. Store the GPU prefix directly
at the normal row stride. After both devices finish, narrow the two CPU
bands into the matching FP16 output slots. Time through that join. Also
measure through the down projection and residual add against the ordinary
fused FFN, which runs in one command buffer.

The input for this layer experiment is deterministic, materialized FP32
data. Check every FP16 gate/up element against Metal and every FP32
residual against the fused path. Fill the destination with NaNs before
the check to catch unwritten channels. All three splits matched both
outputs exactly. Reverse the order of the four configurations between
rounds, rotate the starting point, and exclude runs overlapping other
inference or builds.

On AC power with Go 1.27.5, the six-round screen at eight Go workers gave
these median wall times. Speedups are medians of the ratios within rounds.

| AMX channels per projection | Gate/up pair | Pair speedup | Complete FFN | FFN speedup |
|---:|---:|---:|---:|---:|
| 0 | 24.90 ms | 1.00× | 38.78 ms | 1.00× |
| 1,792 | 21.44 ms | 1.15× | 39.22 ms | 0.99× |
| 2,432 | 20.56 ms | 1.19× | 37.50 ms | 1.03× |
| 3,072 | 19.50 ms | 1.28× | 36.52 ms | 1.06× |

At 3,072 channels, the median CPU projection took 9.13 ms, the GPU
command took 13.87 ms and the host join took 0.69 ms. The same split
won the isolated pair at four and 12 Go workers as well. This revises
the op-level estimate above for AMX prefill. The isolated layer starts
with its activation ready on both devices and uses fresh command buffers.
The decoder normally produces that activation, runs the FFN and reuses
scratch within a larger command. A runtime change needs a sustained
comparison and a cold-cache TTFT measurement at that decoder boundary.
Both followed. With an event inside one command buffer instead of fresh
command buffers, the gain carries over to the decoder
([measurements](../perf-notes-serving.md#sharing-long-prompt-batches-with-the-cpu-december-24-2026)).

The scheduling precedent commits the GPU slice before running the CPU
slice on the caller. FusionML's experiments show why input readiness
matters when moving the split inside a model.
[oMLX dispatch](https://github.com/jundot/omlx/blob/afdf706e904599741c600d87d135a55014186df9/omlx/custom_kernels/quant_matmul/csrc/ane/ane_hybrid.mm#L2783-L2826)
· [FusionML](https://arxiv.org/abs/2607.22785)
