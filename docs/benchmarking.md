# Benchmarking & the cgo gate (§V5, §C3)

> **In plain terms:** this document explains how we prove that a "faster"
> version of the code is actually faster. Every speed claim in GoAI comes
> with a measured before/after number, produced by a repeatable benchmark —
> and a change that cannot show such a number does not get merged. The rest
> of the page records those numbers and the rules for producing them.


**Abbreviations in this document:** **GELU** = the Gaussian-error activation function; **BLIS** = a modern BLAS-like kernel library; **CE** = cross-entropy.

Every optimization task (§T11, §T12, …) must show a benchmark delta against the
Pure-Go reference before it lands, and cgo is only considered after the Pure-Go
path is optimized to its ceiling and still loses by the §C3 threshold.

The [inference investigation guide](inference-performance-method.md) covers prompt-boundary sweeps, work counts, bandwidth limits, and output checks on real requests.

## Llama attention LoRA on Apple M2 Pro, 2027-01-02

`nlp.ApplyLoRALlama` attaches query, key, value and output adapters
from a chosen zero-based block through the final block. Only pass
the returned factors to a standalone optimizer. Alternatively use
`model.PrepareLoRA` followed by the batch's AdamW session. This
trains only adapter factors, even with a tied frozen embedding and
output. Rebuild the batch after changing the base or input sequence,
and rebuild decoder caches after an update.

Preparation saves the residual and normalized input to the first
adapted block and its three frozen base projections. Later projections
depend on earlier adapter updates and are recomputed. The final block
uses the full prompt through attention, then gathers only supervised
rows before the output projection and feed-forward network for eligible
CPU reductions. Native SIMD FP32 keeps the original row count because
a trial changed a gradient by 2.6e-9. Tests require exact parity with
the fresh adapter tape, including after updates.

The six-block model uses 128 tokens, width 128, vocabulary 4096,
four query heads, two KV heads and SwiGLU width 384. Rank-8 adapters
use scale 2 and train on the last 16 tokens. Fresh runs the new adapters
on an ordinary tape with gradients restricted to adapter weights and
an already compact vocabulary projection. Both reuse implementations
cache the frozen projections. PyTorch 2.12.1 eager CPU also compacts
the final block after attention. Updates include AdamW with learning
rate 0.001, weight decay 0.01 and epsilon 0.0001. GoAI uses FP64
moments for BF16 and FP32 moments for FP32. PyTorch uses fused AdamW
with parameter-precision state.

Median milliseconds per update follow. Prepare is the separate one-time
GoAI cost. The two PyTorch columns use matching and FP32 storage.

| Workers | Dtype | Adapted blocks | Fresh | Prepare | Reuse | Torch | Torch FP32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | BF16 | 3 | 9.781 | 2.253 | 6.642 | 40.296 | 3.347 |
| 1 | BF16 | 1 | 6.413 | 3.603 | 1.957 | 13.342 | 1.116 |
| 1 | FP32 | 3 | 9.768 | 2.354 | 6.410 | 3.348 | 3.348 |
| 1 | FP32 | 1 | 6.578 | 3.800 | 1.953 | 1.124 | 1.124 |
| 8 | BF16 | 3 | 7.847 | 1.900 | 5.107 | 35.002 | 4.376 |
| 8 | BF16 | 1 | 5.179 | 3.034 | 1.358 | 11.948 | 1.411 |
| 8 | FP32 | 3 | 7.883 | 2.057 | 4.778 | 4.291 | 4.291 |
| 8 | FP32 | 1 | 5.350 | 3.227 | 1.233 | 1.431 | 1.431 |

Reuse improved fresh GoAI medians by 1.47–4.34×. Final-block compaction
contributed 1.09–1.49× over the prepared pilot. GoAI won all four
matching BF16 cases by 6.07–8.80×. PyTorch won three of four matching
FP32 cases. The single adapted block on eight workers was 1.16× faster
in GoAI FP32. Results apply to these small repeated-sequence fixtures.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/lora ./nlp`
and run `python internal/benchcompare/llama_lora_compare.py /tmp/lora`.
The optional second binary disables last-block row compaction. The
runner reverses order each of eight rounds with four timed updates
per sample after warmup. See [all adapter trials](../internal/benchcompare/leadership/evidence/m2-llama-lora-20270102/timings.csv).

## Narrow adapter products on Apple M2 Pro, 2027-01-02

The default CPU build can now pack one 8- or 16-column right panel
and reuse it across 16-row output tiles on physical M2 systems.
Each product widens FP32 operands to FP64, visits features in order
and converts the finished tile back to FP32. The kernel uses only
the live matrix banks, avoiding a padded 32-column result. Tests
compare all cells with ordered fused multiply-add, check both sides
of the output buffer, and cover padded and transposed views and NaNs.

The [first sweep](../internal/benchcompare/leadership/evidence/m2-adapter-panels-20270102/timings.csv)
compared a transposed-product pilot with direct narrow tiles.
The direct path reduced the 32 × 1024 × 16 adapter input-gradient
product from 61.22 to 15.43 µs on one worker. It also slowed the
1024 × 16 × 8 weight gradient on eight workers from 5.01 to 20.41 µs.
That short gradient stays on NEON. The final choice keeps the existing
transposed rank-16 path for shapes where it was already effective.
A separate experiment delaying output conversion gave inconsistent
results and was dropped.

The [control](../internal/benchcompare/leadership/evidence/m2-adapter-panels-20270102/control.csv)
compares the final dispatch against `e146361fb` and the unrestricted
pilot. Median microseconds per prepared FP32 update include forward,
both adapter gradients and AdamW, excluding input gradients and
one-time preparation. GoAI and PyTorch 2.12.1 eager CPU both cache
the frozen projection. PyTorch uses native FP32 products and fused
AdamW. The [prepared adapter procedure](#prepared-lora-and-qlora-updates-on-apple-m2-pro-2027-01-02)
describes the shared NF4, token and weight fixtures.

| Workers | Base | Rows × width × rank | Before | After | PyTorch |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Dense | 16 × 1024 × 8 | 89.75 | 70.44 | 92.29 |
| 1 | NF4 | 16 × 1024 × 8 | 89.79 | 70.33 | 90.43 |
| 1 | Dense | 64 × 512 × 16 | 134.46 | 116.35 | 94.37 |
| 1 | NF4 | 64 × 512 × 16 | 136.34 | 118.36 | 93.46 |
| 8 | Dense | 16 × 1024 × 8 | 85.47 | 73.93 | 190.84 |
| 8 | NF4 | 16 × 1024 × 8 | 85.68 | 74.11 | 191.07 |
| 8 | Dense | 64 × 512 × 16 | 126.11 | 115.72 | 184.53 |
| 8 | NF4 | 64 × 512 × 16 | 128.09 | 115.78 | 188.18 |

All eight GoAI update medians improved by 1.09–1.28×. PyTorch still
won both single-worker rank-16 cases. The largest isolated improvement
in the control was 4.04× for the 32 × 1024 × 16 input gradient.
The previously slower short weight gradient took 5.25 µs versus 5.15 µs
on the same NEON path.

Copy `nn/lora_products_bench_test.go` to the base revision, then use
Go 1.27.5 to build both revisions with
`CGO_ENABLED=0 go test -c -o /tmp/binary ./nn` using distinct paths.
With the exported NF4 files, run
`python internal/benchcompare/adapter_products.py /tmp/adapter-nf4 /tmp/before /tmp/after`.
An optional fourth argument supplies a pilot binary. Each of eight
alternating rounds measures 128 warm calls at one and eight workers.

## ARM64 adapter updates on Apple M2 Pro, 2027-01-02

A single-worker profile of prepared FP32 LoRA updates put 14% of
samples directly in the forward adapter method and 14% in the first
adapter weight gradient kernel. An experiment reversing that matrix
product slowed rank 8 and gave no consistent rank-16 gain, so the
original matrix dispatch remains. The workspace now vectorizes the
addition of the adapter contribution and scaling of the cotangent.
Forward uses FP64 fused multiply-add with a final FP32 store. At
scales 1 and 2, the product has at most 24 significant bits and one
FP32 fused multiply-add gives the same rounded sum. The backward pass
keeps FP32 multiplication. Short tails retain scalar execution.

Median microseconds per prepared update on eight workers follow.
The [prepared adapter procedure](#prepared-lora-and-qlora-updates-on-apple-m2-pro-2027-01-02)
defines the fixtures, NF4 export, cached projection and AdamW step.
All implementations use effective scale 2, including PyTorch 2.12.1
eager CPU with fused AdamW. Accelerate controls its own worker count.

| Base | Rows × width × rank | CPU before | CPU after | BLAS before | BLAS after | PyTorch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 16 × 1024 × 8 | 105.91 | 83.94 | 41.38 | 29.32 | 168.95 |
| NF4 | 16 × 1024 × 8 | 105.77 | 84.44 | 41.54 | 29.33 | 163.99 |
| Dense | 64 × 512 × 16 | 142.24 | 119.01 | 51.93 | 32.34 | 161.69 |
| NF4 | 64 × 512 × 16 | 142.38 | 119.67 | 52.30 | 32.52 | 164.49 |

Across one and eight workers the [final control](../internal/benchcompare/leadership/evidence/m2-adapter-vector-20270102/control.csv)
improved every median by 1.17–1.26× on pure Go and 1.41–1.61× with
BLAS. The general vector path accounted for most of the gain. The
scale shortcut added up to 4% over that pilot. PyTorch still led the
single-worker pure Go rank-16 cases by about 1.34×. At rank 8 the
single-worker results were close and the lead reversed between the
[first sweep](../internal/benchcompare/leadership/evidence/m2-adapter-vector-20270102/timings.csv)
and the control. BLAS led cached PyTorch by 2.75–5.76×. Tests compare
against the tape and scalar arithmetic, including in-place addition,
subnormals, cancellation, exceptional inputs and odd lengths.

Use Go 1.27.5 to build the CPU and BLAS nn test binaries from
`021d134e8` and the new revision. Using the same exported NF4 files,
run `python internal/benchcompare/adapter_batch_compare.py --vector /tmp/adapter-nf4 /tmp/old-cpu /tmp/old-blas /tmp/new-cpu /tmp/new-blas`.
Optionally append CPU and BLAS pilot binaries with the scale shortcut
disabled. Each of eight alternating rounds measures 128 warm updates.

## Prepared LoRA and QLoRA updates on Apple M2 Pro, 2027-01-02

For repeated updates on fixed activations, call `Prepare(x)` on a
LoRA or QLoRA workspace, then `ForwardPrepared(batch)` and `Backward`.
The batch owns a copy of the input, its transpose view and the frozen
projection. The two matrices cost 4 × rows × (input width + output
width) bytes, 128 or 256 KiB below. Rebuild when the base or input
changes. Only the creating workspace accepts the batch. The adapter
matrices and scale can change between updates. A shared QLoRA scratch
buffer can serve other layers between passes. Requesting the input
gradient can require a new NF4 decode if the scratch was reused.

The M2 CPU kernel also reverses eligible rank-16 matrix products,
computing the transpose using a full 16-row tile. Only the small result
is transposed back. At 64, 96 and 128 rows, widths 128, 256 and 512,
both right layouts and one or eight workers, this improved all 36
matrix medians by 2.01–2.90× over NEON. Bitwise tests include padded
and transposed inputs and fallback on NaNs. See the
[matrix trials](../internal/benchcompare/leadership/evidence/m2-adapter-batch-20270102/matrix.csv).

Median microseconds with eight Go workers or PyTorch threads follow.
Fresh recomputes the frozen projection and decodes NF4 where applicable.
Prepare is the one-time cost. Reuse and Torch both cache the projection.
Each update includes forward, both adapter gradients with the output
as cotangent, and FP32 AdamW. The input gradient is omitted. GoAI's
default CPU build uses ordered FP64 accumulation. The optional Apple
Accelerate BLAS and PyTorch 2.12.1 eager CPU use native FP32 products.
Accelerate controls its own worker count. PyTorch uses fused AdamW.

| Backend | Base | Rows × width × rank | Fresh | Prepare | Reuse | Torch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | Dense | 16 × 1024 × 8 | 240.52 | 131.21 | 107.72 | 179.35 |
| CPU | NF4 | 16 × 1024 × 8 | 311.50 | 213.24 | 107.18 | 174.69 |
| CPU | Dense | 64 × 512 × 16 | 268.55 | 126.42 | 142.96 | 175.56 |
| CPU | NF4 | 64 × 512 × 16 | 299.20 | 158.28 | 146.62 | 175.95 |
| BLAS | Dense | 16 × 1024 × 8 | 73.31 | 49.18 | 42.09 | 179.35 |
| BLAS | NF4 | 16 × 1024 × 8 | 216.25 | 180.72 | 41.56 | 174.69 |
| BLAS | Dense | 64 × 512 × 16 | 79.35 | 46.26 | 52.13 | 175.56 |
| BLAS | NF4 | 64 × 512 × 16 | 107.43 | 71.81 | 52.73 | 175.95 |

Over both worker counts, reuse improved on fresh execution by 1.52–5.40×.
Adding preparation to two warm updates cost less than two fresh updates
in each case. BLAS reported zero median Go allocations per warm update
and led PyTorch by 1.80–4.26×. PyTorch won all four single-worker
comparisons against the pure Go build. Pure Go won all four at eight
workers. Rank-16 pure Go updates fell from 197 to 143 µs for dense
weights and 198 to 147 µs for NF4 between the
[initial sweep](../internal/benchcompare/leadership/evidence/m2-adapter-batch-20270102/timings.csv)
and the [final sweep](../internal/benchcompare/leadership/evidence/m2-adapter-batch-20270102/control.csv).

Reproduce with Go 1.27.5. The existing NF4 export supplies PyTorch with
the same quantized base. The runner reverses implementation order in
alternate rounds, timing 48 calls per sample over eight rounds.

```sh
CGO_ENABLED=0 go test -c -o /tmp/adapter-cpu ./nn
CGO_ENABLED=1 go test -tags=blas -c -o /tmp/adapter-blas ./nn
mkdir -p /tmp/adapter-nf4
GOAI_BENCH_NF4_EXPORT=/tmp/adapter-nf4 /tmp/adapter-cpu -test.run='^$' -test.bench='^BenchmarkNF4Training$/cpu/reuse/adapter' -test.benchtime=1x
python internal/benchcompare/adapter_batch_compare.py /tmp/adapter-cpu /tmp/adapter-blas /tmp/adapter-nf4
CGO_ENABLED=0 go test ./backend/cpu -run '^$' -bench '^BenchmarkNarrowAdapterAMX$' -benchmem -benchtime=100x -count=8 -cpu=1,8
```

## Llama fine-tuning sessions on Apple M2 Pro, 2027-01-02

`LlamaFineTuneBatch.NewAdamWSession` binds AdamW state to the trainable
parameters and accepts successive prepared sequences of different lengths
from the same model and freeze depth. On eligible M2 CPU builds it reuses
up to 256 MiB of temporary tensor storage across synchronous updates.
The returned loss lives outside that storage. Other backends use ordinary
allocation. Contiguous FP32 weights use FP32 optimizer arithmetic and state.
The other three floating-point formats use FP64 moments.

A four-second profile of the earlier FP32 readout update attributed
97.45% of allocated bytes to FP32 tensor allocations. The session returns
zeroed workspace slices and reuses their descriptors only when the size
and address match. On workspaces with exact FP32 mean loss, a trimmed
response without remaining masked positions can also reuse the logits
for its gradient. SIMD builds with approximate unmasked loss keep the
existing masked calculation.

The benchmark uses six blocks, 128 input tokens, 16 supervised labels,
width 128 and vocabulary 4096. Both GoAI arms reuse prepared activations
and use the same optimizer precision. Separate calls use the existing
`LossAndGrad` followed by AdamW. Sessions include both operations in
`Step`. PyTorch 2.12.1 eager CPU uses the same cached boundary and
fused AdamW with parameter-precision state. All arms use learning rate
0.001, weight decay 0.01 and epsilon 0.0001. Optimizer initialization
and frozen-block preparation are outside the measured interval.

Median milliseconds and decimal MB allocated per warm update on eight
workers follow. Torch columns show time with matching storage and FP32.
Allocation measurements exclude memory retained between updates.

| Dtype | Frozen | Separate ms | Session ms | Separate MB | Session MB | Torch ms | Torch FP32 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3 | 6.919 | 6.414 | 10.05 | 2.50 | 46.715 | 4.960 |
| BF16 | 5 | 2.675 | 2.605 | 5.45 | 2.16 | 21.370 | 2.084 |
| BF16 | 6 | 0.638 | 0.607 | 1.79 | 0.71 | 9.437 | 0.611 |
| FP32 | 3 | 6.542 | 5.990 | 17.80 | 1.31 | 5.035 | 5.035 |
| FP32 | 5 | 2.746 | 2.481 | 8.86 | 1.13 | 2.089 | 2.089 |
| FP32 | 6 | 0.762 | 0.633 | 2.84 | 0.17 | 0.610 | 0.610 |

Across one and eight workers all 12 session medians improved by
1.03–1.20× over separate calls. BF16 led matching PyTorch by 6.35–15.56×.
PyTorch FP32 won all six FP32 comparisons. The eight-worker BF16
readout was within 1% of PyTorch FP32. On one worker with five blocks
frozen, FP32 allocated 50.7 KB per update versus 6.94 MB previously.
Tests compare retained losses and parameter bits across five updates
with alternating lengths, varying masks and rejected inputs.

The [first sweep](../internal/benchcompare/leadership/evidence/m2-llama-session-20270102/timings.csv)
isolates the exact FP32 loss shortcut. The
[final sweep](../internal/benchcompare/leadership/evidence/m2-llama-session-20270102/control.csv)
also reuses descriptors. This reduced allocation counts in all cases
versus separate calls, though the three-frozen-block single-worker
BF16 median was 2.3% slower than the workspace-only pilot.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/session ./nlp`
and run `python internal/benchcompare/llama_session_compare.py /tmp/session`.
For the final sweep's optional pilot binary leave the workspace view
slice nil. The runner alternates order over eight rounds of four updates.

## Llama frozen blocks on Apple M2 Pro, 2027-01-02

`Llama.PrepareFineTune` computes the embedding and a chosen number of
frozen leading blocks once per token sequence. Repeated calls to
`LlamaFineTuneBatch.LossAndGrad` train the remaining blocks, final
normalization and output. Only give the batch's parameters to AdamW.
The prepared sequence retains a single residual matrix, 32 KiB in BF16
or 64 KiB in FP32 for this fixture. Rebuild after changing frozen
weights, configuration or routing. In-place changes to frozen weights
cannot be detected. Tied or overlapping trainable storage is rejected.

A six-block model processes 128 tokens and trains on the last 16.
It has width 128, vocabulary 4096, four query heads, two KV heads and
SwiGLU width 384. Recompute already skips gradients for frozen weights
and projects only the supervised rows. Reuse additionally skips the
frozen forward work. With every block frozen, GoAI and PyTorch trim
the prompt before final normalization. Both use AdamW with learning
rate 0.001, weight decay 0.01 and epsilon 0.0001. GoAI uses FP64
moments. PyTorch 2.12.1 eager CPU uses fused AdamW with moments in
parameter precision. Parameter updates may round differently.

Median milliseconds on eight workers follow. Prepare is a one-time
cost for GoAI. All update columns include forward, backward and the
optimizer. Both PyTorch columns reuse cached frozen activations.

| Dtype | Frozen blocks | Recompute | Prepare | Reuse | Torch same dtype | Torch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3 | 8.719 | 1.832 | 7.006 | 45.619 | 4.926 |
| BF16 | 5 | 5.665 | 2.971 | 2.663 | 21.398 | 2.067 |
| BF16 | 6 | 4.281 | 3.539 | 0.675 | 9.778 | 0.616 |
| FP32 | 3 | 8.803 | 2.037 | 7.079 | 4.984 | 4.984 |
| FP32 | 5 | 6.023 | 3.094 | 2.895 | 2.101 | 2.101 |
| FP32 | 6 | 4.642 | 3.675 | 0.810 | 0.620 | 0.620 |

Across one and eight workers, warm updates improved 1.22–6.34× over
recomputation. Adding the median preparation time to two warm updates
cost less than two recomputations in every case. The largest gain was
BF16 with all blocks frozen, where eight-worker allocation fell from
7.34 to 1.90 MB per update. GoAI beat cached BF16 PyTorch by 5.87–14.49×.
Cached FP32 PyTorch won all 12 comparisons. These measurements cover
repeated sequences on a small CPU model. Single-use inputs may see
little benefit once preparation is included.

With Go 1.27.5 build `CGO_ENABLED=0 go test -c -o /tmp/tune ./nlp`
and run `python internal/benchcompare/llama_finetune_compare.py /tmp/tune`.
The optional second binary is a pilot without the prompt trim before
final normalization. Eight alternating rounds time four warm calls
per sample. See [all timings and allocations](../internal/benchcompare/leadership/evidence/m2-llama-finetune-20270102/timings.csv).

## Llama AdamW updates on Apple M2 Pro, 2027-01-02

`Llama.LossAndGrad` runs a private tape and returns gradients in
parameter order. Plain CPU mean loss can overwrite the private logits
with the loss gradient. When labels use `nn.WithIgnoreIndex`, the
model keeps all context through attention and can project only the
supervised rows. Scaled logits and per-token losses use ordinary
projection. The half path falls back to dense projection for an
all-ignored batch so mean loss stays NaN and gradients stay zero.

The benchmark includes a full forward pass, mean cross-entropy, all
parameter gradients and an AdamW update. It trains an untied two-block
model with 128 tokens, width 128, vocabulary 8192, four query heads,
two KV heads and SwiGLU width 384. The final 128, 16 or 1 tokens are
supervised. PyTorch 2.12.1 eager CPU also slices hidden states before
projection and uses fused AdamW. Both optimizers use learning rate
0.001, weight decay 0.01 and epsilon 0.0001. The default epsilon gave
nonfinite PyTorch FP16 loss in a discarded trial. GoAI uses FP64
moments and PyTorch uses parameter-precision moments, so update
trajectories can differ. The FP32 comparison keeps the model in FP32.

Median milliseconds per update with eight workers on Go 1.27.5 follow.
The dense baseline uses the existing forward and backward API at
`dbf20688b`. Both GoAI arms include the same gradient lookup and optimizer.

| Dtype | Labels | Dense | LossAndGrad | Torch same dtype | Torch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 128 | 8.893 | 8.564 | 172.725 | 5.052 |
| FP16 | 16 | 8.054 | 5.698 | 47.736 | 4.296 |
| FP16 | 1 | 7.087 | 5.395 | 29.958 | 3.936 |
| BF16 | 128 | 8.194 | 7.966 | 159.846 | 5.118 |
| BF16 | 16 | 7.505 | 5.710 | 43.243 | 4.289 |
| BF16 | 1 | 7.038 | 5.293 | 27.025 | 3.993 |
| FP32 | 128 | 9.151 | 8.774 | 5.047 | 5.047 |
| FP32 | 16 | 8.539 | 5.788 | 4.339 | 4.339 |
| FP32 | 1 | 8.037 | 5.305 | 3.908 | 3.908 |

On one and eight workers the new path improved all 18 GoAI medians
by 1.03–1.71×. The half cases ran 3.51–20.17× faster than native
half PyTorch. PyTorch FP32 won all 18 comparisons. For a single BF16
label on eight workers, allocations fell from 16.72 to 9.65 MB.
Tests compare all gradients with dense execution and the half model's
parameters after successive full, one-label and 16-label updates.
Native SIMD FP32 changes reduction rounding when the projection
shrinks. Its compacted gradients must match the existing projected
objective exactly and dense execution within the projected-loss
test's ADR-0021 tolerance, with exact masked zeros.

The [initial sweep](../internal/benchcompare/leadership/evidence/m2-llama-step-20270102/timings.csv)
tried separate vector and outer-product kernels, losing about 10% on
one-worker single-label half updates. The
[final sweep](../internal/benchcompare/leadership/evidence/m2-llama-step-20270102/control.csv)
only splits the transposed vocabulary contraction across narrower
output tiles when multiple workers are available. This improved both
eight-worker single-label half cases by 1.20× over the pilot.

Build with `CGO_ENABLED=0 go test -c -o /tmp/step ./nlp` and run
`python internal/benchcompare/llama_step_compare.py /tmp/step`.
To include the optional pilot, pass a second binary built with the
base revision's `backend/cpu/gemm_half.go`. The harness alternates
implementation order over eight rounds of four updates after warmup.

## Half Llama training on Apple M2 Pro, 2027-01-02

`nlp.NewLlamaWithDtype` initializes the untied Llama model directly in
FP16, BF16, FP32 or FP64. The existing constructor defaults to FP64.
The half path keeps token IDs in FP64 to distinguish, for example,
2048 from 2049. Supply targets as FP64 indices. Cross-entropy returns
the logits dtype. It widens a vocabulary row at a time, sums in FP64
and saves exponentials for the gradient within each backward row.
Embedding gradients accumulate repeated tokens in input order.

The base revision `8ea3b923d` lacked half embedding and cross-entropy
registrations. The baseline below is the first working half model with
generic reference loss and embedding access, before the CPU kernels
and initialization changes. On the larger BF16 fixture, a CPU profile
attributed 20.9% of samples to reference loss and 30.9% to its backward
pass, including callees. The optimized path sped up the complete passes
by 3.84–7.59× over that baseline. Block conversion during seeded
initialization improved setup by 1.47–1.60×.

The small fixture has 32 tokens, width 64, vocabulary 2048 and one
block. The larger one has 128 tokens, width 128, vocabulary 4096 and
two blocks. Both use four query heads, two KV heads, causal attention,
RoPE, RMSNorm and SwiGLU with hidden width three times the model width.
Median milliseconds include embedding through logits, mean token
cross-entropy and every parameter gradient. Setup and AdamW are
excluded. These small CPU fixtures do not establish large-model throughput.

| Workers | Fixture | Dtype | Baseline | GoAI | Torch half | Torch FP32 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Small | FP16 | 5.898 | 1.165 | 4.994 | 0.688 |
| 1 | Small | BF16 | 4.497 | 1.102 | 4.346 | 0.655 |
| 1 | Larger | FP16 | 47.457 | 9.806 | 122.777 | 4.249 |
| 1 | Larger | BF16 | 37.391 | 9.735 | 119.631 | 4.321 |
| 8 | Small | FP16 | 5.711 | 0.981 | 4.847 | 0.976 |
| 8 | Small | BF16 | 4.271 | 0.882 | 4.487 | 0.891 |
| 8 | Larger | FP16 | 43.810 | 5.772 | 106.144 | 3.664 |
| 8 | Larger | BF16 | 33.098 | 5.595 | 95.262 | 3.582 |

GoAI led eager PyTorch 2.12.1 with matching half storage by 3.94–18.39×.
PyTorch with the same initial values held in FP32 won seven of eight
cases. Both small eight-worker FP32 comparisons were within 2%.
Accumulation precision and intermediate rounding differ across libraries.
Tests separately compare all GoAI parameter gradients with the reference
backend over two AdamW steps, and check padded logits, ignoring targets,
smoothing, z-loss and all three loss reductions.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nlp`.
For the baseline keep the typed constructor, test fixture and half
reference registrations on the base revision. Build that as `/tmp/before`.
Run `python internal/benchcompare/llama_half_compare.py /tmp/before /tmp/after`.
The optional third binary is the row kernel without the NEON gradient
shortcut. Eight rounds reverse implementation order on alternate rounds,
with four warm passes per sample.
See [training and initialization trials](../internal/benchcompare/leadership/evidence/m2-llama-half-20270102/timings.csv).

## Grouped attention training on Apple M2 Pro, 2027-01-02

The default CPU build now uses M2 matrix tiles for eligible grouped
and multi-query attention gradients at 128–512 tokens. FP64 workers
own whole KV groups and continue shared gradient sums across heads.
FP32 workers keep separate FP64 partials per query head and merge
them in the existing order. At head widths of at least 64 the FP32
score kernel uses four independent matrix products to preserve the
four-lane NEON reduction. It borrows the grouped gradient buffers
before the first gradient write. Standard FP32 heads use extra scratch
for those scores. Short, equal-length grouped FP64 forward calls can
also use matrix tiles starting at 128 tokens.

The table reports median milliseconds for a warm causal forward pass
and all three gradients on eight workers. Each case uses eight query
heads with width 64. PyTorch 2.12.1 eager CPU uses scaled dot-product
attention with the same dtype, inputs and grouped-query setting.
Numbers are medians of eight rounds with five passes per sample and
reversed implementation order on alternate rounds.

| Dtype | Tokens | KV heads | GoAI before | GoAI after | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 128 | 2 | 0.743 | 0.563 | 0.542 |
| FP32 | 256 | 1 | 2.056 | 1.077 | 1.752 |
| FP32 | 256 | 2 | 2.053 | 1.069 | 1.121 |
| FP32 | 256 | 4 | 2.078 | 1.071 | 1.086 |
| FP32 | 256 | 8 | 1.407 | 1.240 | 0.861 |
| FP32 | 512 | 2 | 7.307 | 3.446 | 3.848 |
| FP32 | 512 | 4 | 7.282 | 3.404 | 3.472 |
| FP64 | 128 | 2 | 2.367 | 0.857 | 1.086 |
| FP64 | 256 | 1 | 15.045 | 3.661 | 4.403 |
| FP64 | 256 | 2 | 7.732 | 2.311 | 2.616 |
| FP64 | 256 | 4 | 4.578 | 1.910 | 2.528 |
| FP64 | 256 | 8 | 1.907 | 1.699 | 1.933 |
| FP64 | 512 | 2 | 29.599 | 7.856 | 10.714 |
| FP64 | 512 | 4 | 16.360 | 6.190 | 9.270 |

Across one and eight workers, GoAI won all 14 FP64 medians and five
of 14 FP32 medians. PyTorch won all seven single-worker FP32 cases.
Some differences were under 2%. The unchanged standard FP64 control
moved by 12% on eight workers. At 512 tokens with two KV heads the
eight-worker FP64 allocation median rose from 6.31 to 12.07 MB as
the matrix path uses two dense adjoint buffers per active worker.
The equivalent FP32 median fell from 6.05 to 5.43 MB.

The [first sweep](../internal/benchcompare/leadership/evidence/m2-gqa-tiles-20270102/timings.csv)
compares grouped gradient tiles with NEON scores (pilot) against
four-lane tiled scores (after). The [final sweep](../internal/benchcompare/leadership/evidence/m2-gqa-tiles-20270102/control.csv)
also enables standard FP32 score tiles and short grouped FP64 forward
calls. Bitwise tests compare all gradients against the previous CPU
reductions, including saved causal probabilities and full attention.

With Go 1.27.5, copy the updated `nn/mha_half_test.go` onto base
`0cc3d6cb1` and build both revisions with
`CGO_ENABLED=0 go test -c -o /tmp/binary ./nn` using distinct paths.
Run `python internal/benchcompare/grouped_attention_compare.py /tmp/before /tmp/after`.
For the optional pilot binary restrict tiled FP32 scores to grouped
heads and retain the original 256-token FP64 forward threshold.

## Half attention training on Apple M2 Pro, 2027-01-02

CPU and reference `OpMHA` and `OpMHABackward` now accept matching
FP16 or BF16 operands. The CPU forward widens one batch into pooled
FP64 scratch and reuses the query buffer for output. Each backward
worker packs one KV group and accumulates its gradients across query
heads in order. Eligible M2 matrix tiles resume from the preceding
head's FP64 accumulator. Other shapes use the existing streaming
backward kernel. Tests check the tile results before narrowing, plus
the final tape outputs against an independent FP64 reference.

At `f280ea65e` half attention required explicit casts. The table gives
median milliseconds for causal attention with eight query heads of
width 64 and two KV heads, including forward and all three gradients.
The cast arms convert Q, K, V and the upstream gradient, then convert
all results back. PyTorch 2.12.1 eager CPU uses scaled dot-product
attention with grouped queries enabled where needed. Native and FP32
arithmetic can round differently from GoAI's ordered FP64 reductions.

| Workers | Tokens | Dtype | GoAI FP64 casts | GoAI FP32 casts | Direct | Torch native | Torch FP64 casts | Torch FP32 casts |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | FP16 | 61.180 | 47.797 | 16.944 | 233.455 | 24.385 | 8.528 |
| 1 | 512 | BF16 | 60.122 | 47.777 | 17.040 | 207.391 | 24.485 | 8.624 |
| 8 | 128 | FP16 | 2.846 | 0.870 | 1.163 | 5.873 | 1.224 | 0.687 |
| 8 | 128 | BF16 | 2.546 | 0.780 | 1.074 | 4.954 | 1.278 | 0.686 |
| 8 | 256 | FP16 | 8.608 | 2.255 | 2.523 | 24.144 | 2.735 | 1.269 |
| 8 | 256 | BF16 | 8.172 | 2.190 | 2.647 | 20.388 | 2.803 | 1.253 |
| 8 | 512 | FP16 | 31.390 | 7.506 | 8.103 | 89.502 | 10.064 | 3.892 |
| 8 | 512 | BF16 | 30.561 | 7.436 | 8.344 | 76.594 | 10.127 | 3.899 |

Across the [final sweep](../internal/benchcompare/leadership/evidence/m2-half-mha-20270102/final.csv),
direct GoAI beat native PyTorch in all 20 cases, peaking at 13.78×.
PyTorch with FP32 casts won 18 cases. GoAI's FP32 casts also won nine
of ten eight-worker cases. Direct execution improved over GoAI FP64
casts by up to 3.87×, with a 2% loss at 32 tokens on one BF16 worker.
Reusing query storage removed one FP64 query-sized scratch region.
Against the separate-output pilot, eight-worker timings varied from
11% slower to 10% faster. At 512 tokens, FP16 allocations fell from
14.18 MB to 11.88 MB, still above 10.82 MB with GoAI FP32 casts.
Pooled scratch allocations depend on scheduling and garbage collection.

The [initial sweep](../internal/benchcompare/leadership/evidence/m2-half-mha-20270102/timings.csv)
compares streaming gradients (pilot) with ordered matrix tiles (direct).
The [forward control](../internal/benchcompare/leadership/evidence/m2-half-mha-20270102/control.csv)
then lowers the half forward tile threshold from 256 to 128 tokens.
This improved the 128-token cases by 1.13–1.54×.

Reproduce on Go 1.27.5 with `CGO_ENABLED=0 go test -c -o /tmp/mha ./nn`
and `python internal/benchcompare/mha_half_compare.py /tmp/mha`.
The harness reverses implementation order each of eight rounds with
four warm passes per sample. For the optional second binary, give
`halfMHA.forward` a separate FP64 output slice of length `nq`.

## Half RoPE training on Apple M2 Pro, 2027-01-02

GoAI now runs split-half rotary position embeddings and their input
gradient directly on FP16 and BF16 CPU tensors. Workers widen one row
at a time, rotate in FP64 with the existing angle cache and narrow
through FP32. Forward also supports in-place output. Tests cover
position offsets, interpolation, YaRN, xPos, partial rotation with
frequency factors and gain, and strided tape inputs.

The baseline at `d3b2049ac` requires explicit casts. The benchmark
casts the input and upstream gradient to FP32 and converts both results
back to the storage dtype. All timings include a warm forward pass and
the input gradient through autograd. The PyTorch 2.12.1 eager CPU arms
use cached split-half coefficients, two addcmul operations and a
concatenation, with native or FP64 arithmetic. Native half rounding
differs from GoAI. This comparison covers a single rotation, excluding
attention, projections and angle setup.

Median microseconds over eight alternating rounds of twelve passes on
Go 1.27.5 with eight workers and position offset 17 follow. Shapes are
tokens × heads × head width.

| Dtype | Shape | GoAI FP32 casts | GoAI direct | PyTorch FP64 | PyTorch native |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | 32 × 4 × 64 | 28.78 | 14.84 | 67.96 | 48.71 |
| FP16 | 128 × 16 × 64 | 326.01 | 117.08 | 760.43 | 521.55 |
| FP16 | 512 × 32 × 128 | 2247.70 | 784.07 | 3519.90 | 872.51 |
| BF16 | 32 × 4 × 64 | 28.68 | 13.09 | 72.25 | 53.56 |
| BF16 | 128 × 16 × 64 | 291.47 | 136.21 | 773.64 | 551.66 |
| BF16 | 512 × 32 × 128 | 2204.79 | 774.55 | 3684.86 | 1255.39 |

Direct execution reduced the largest pass from 41.95 MB to about
8.4 MB allocated. Native PyTorch won the two larger single-worker
FP16 cases by 1.54× and 2.04×. GoAI won the other ten cases.

The [first sweep](../internal/benchcompare/leadership/evidence/m2-half-rope-20270102/timings.csv)
compares the initial per-pair xPos branch (pilot) against separate
loops (direct), a 1.08–1.21× improvement. The
[scheduling control](../internal/benchcompare/leadership/evidence/m2-half-rope-20270102/control.csv)
uses separate loops as the pilot. Counting cached rotations by element
between 131072 and 262143 elements let the pool reuse active workers.
This improved the medium eight-worker FP16 and BF16 cases by 1.22×
and 1.05×. Single-worker medians drifted up to 11% slower even though
the scheduling change only affects parallel execution.

Run `CGO_ENABLED=0 go test -c -o /tmp/rope ./nn` followed by
`python internal/benchcompare/rope_half_compare.py /tmp/rope`.
For the optional pilot argument supply a second binary built with the
original `width*8` scheduling weight for all shapes.

## Half RMSNorm training on Apple M2 Pro, 2027-01-02

CPU RMSNorm now accepts matching FP16 or BF16 input, scale and
upstream gradient. The forward kernel supports reusable destinations.
The backward kernel computes the sum of squares and gradient dot
product in one row pass. It reduces scale gradients in 128-column
blocks, visiting rows in order. Both kernels widen rows exactly to
FP32, accumulate in FP64 and round once per output through FP32.
The reference backend casts entire inputs to FP64 for comparison.

At `62dc4b0f0` there was no direct half kernel. The GoAI baseline
explicitly casts the three inputs to FP64 and converts all three
results back. Each measurement includes the forward pass, tape and
both gradients. PyTorch 2.12.1 eager CPU uses functional RMSNorm and
autograd with either the same FP64 casts or native half inputs.
All arms use the same values and epsilon of 1e-5. Native PyTorch
may differ in intermediate precision and reduction order.

Median microseconds over eight alternating rounds of six warm passes
with eight workers on Go 1.27.5 follow.

| Dtype | Rows × width | GoAI casts | GoAI direct | PyTorch casts | PyTorch native |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | 32 × 128 | 55.1 | 25.7 | 71.3 | 67.8 |
| FP16 | 128 × 1024 | 1160.2 | 293.3 | 816.7 | 799.3 |
| FP16 | 512 × 4096 | 15244.5 | 2483.7 | 4958.2 | 2484.7 |
| BF16 | 32 × 128 | 40.4 | 24.7 | 72.0 | 67.3 |
| BF16 | 128 × 1024 | 797.4 | 292.2 | 817.1 | 773.6 |
| BF16 | 512 × 4096 | 8615.1 | 2448.7 | 5175.8 | 2531.7 |

The largest training pass allocated about 8.5 MB instead of 75.6 MB.
The largest FP16 native comparison was effectively tied. At one worker
native PyTorch was faster on both larger shapes in both dtypes.
Combining the two backward reductions yielded 1.14–1.24× over the
pilot with separate loops across the twelve cases.

Run `CGO_ENABLED=0 go test -c -o /tmp/rms ./nn` followed by
`python internal/benchcompare/rms_half_compare.py /tmp/rms`.
To include the optional pilot, pass a second binary built with the
sum of squares in a separate loop before the backward dot product.
See [all RMSNorm trials](../internal/benchcompare/leadership/evidence/m2-half-rms-20270102/timings.csv).

## Paired SwiGLU gradients on Apple M2 Pro, 2027-01-02

The CPU workspace uses the tape's existing matrix gradient eligibility
check. Each projection can compute its weight and activation gradients
concurrently with separate call descriptors. Backward keeps the hidden
input alive through the down projection, then reuses that buffer.
The longer Accelerate run typically used 21 allocations per eligible
pass, up from 9. Tests compare results bit for bit with the same build's
tape, including a pass that drops the input gradient after requesting it.

These are median milliseconds for a warm forward pass and four gradients
with eight workers on Go 1.27.5. The 96-pass control compares Accelerate
FP32 with PyTorch 2.12.1 eager CPU autograd using matching input values.
The workspace reuses storage. Accumulation and activation rounding can
differ across libraries.

| Rows × width × hidden | Serial | Paired build | PyTorch |
| --- | ---: | ---: | ---: |
| 128 × 256 × 768 (serial in both) | 0.590 | 0.597 | 0.739 |
| 128 × 512 × 1536 | 1.913 | 1.656 | 1.616 |
| 256 × 256 × 768 | 1.051 | 0.863 | 1.139 |
| 256 × 512 × 1536 | 3.118 | 2.738 | 2.795 |
| 512 × 256 × 768 | 1.394 | 1.315 | 1.490 |
| 512 × 512 × 1536 | 5.235 | 5.036 | 4.894 |
| 1024 × 256 × 768 | 2.528 | 2.481 | 2.490 |

The 12-pass sweep showed two Accelerate losses of 4.9% and 1.5%
at 128 × 512 × 1536 and 512 × 256 × 768. Both improved in the
longer control. All six eligible default FP32 and six eligible FP64
cases improved 1.02–1.12× in the sweep. The small serial FP64 control
slowed 6.4%. PyTorch won all seven default FP32 and four FP64 cases.
The fastest relative Accelerate result was 1.32× PyTorch.

Build the same `BenchmarkSwiGLUPairs` fixture in `./nn` with
`go test -c` before and after the workspace change (base `e2e6265d5`,
copy the benchmark file onto the base). Use `CGO_ENABLED=0` for the
default pair and `CGO_ENABLED=1 GOEXPERIMENT=simd` for Accelerate.
Run `VECLIB_MAXIMUM_THREADS=8 python internal/benchcompare/swiglu_pairs_compare.py DEFAULT_BEFORE DEFAULT_AFTER ACCEL_BEFORE ACCEL_AFTER`
with absolute binary paths. Append `--control` for the longer run.
Both runs reverse implementation order each of eight rounds.
See the [sweep](../internal/benchcompare/leadership/evidence/m2-swiglu-pairs-20270102/timings.csv)
and [control](../internal/benchcompare/leadership/evidence/m2-swiglu-pairs-20270102/control.csv).

## Pure Go SIMD projection training on Apple M2 Pro, 2027-01-02

With `CGO_ENABLED=0 GOEXPERIMENT=simd`, the FP32 matrix path on
physical M2 systems now reads transposed views directly into the
existing AMX panel layout. Workers reuse a single right panel across
row tiles. Eligible dense forward products share the same implementation.
The default FP64 accumulation path and cgo Accelerate dispatch are
unchanged. This build retains the existing SIMD FP32 accumulation policy.

An initial attempt to pipeline loads in the default FP64 AMX kernel
slowed the wide eight-worker BF16 training fixture by 4% and was
discarded. The SIMD sweep also found losses for tall dense matrices
and some wide outputs. The final path keeps the established kernels
for dense inputs above 256 rows, output widths above 2,048 unless
the right input is transposed, double transposes and incomplete tiles.
Only the original dispatch had regressions in the final layout sweep,
with control medians up to 5.5% slower.

Compared with the same build at `bc5907845`, all 12 training medians
improved. The tape improved 1.26–1.51× and the workspace improved
1.63–1.79×. All 15 output and gradient digests across three workspace
fixtures matched the previous build. PyTorch 2.12.1 CPU won 70 of 72
matrix comparisons and all 12 training comparisons in the short run.

In separate 64-call trials the workspace improved 1.67–1.93×. The
eight-worker 128 × 512 × 1,536 workspace went from 3.226 to 1.790 ms
and from 12.15 MB to 41 KB allocated per pass. PyTorch took 1.702 ms.
GoAI won the middle eight-worker workspace case at 0.711 vs 0.767 ms.
PyTorch won the other 11 training comparisons.

Median milliseconds after warmup over eight alternating rounds of 16
calls. Dense, left and right describe matrix layout, with left or right
indicating the transposed operand. Both libraries use a preallocated
destination for matrix products. Training uses a new tape and Workspace
reuses forward and gradient storage. Both run all three SwiGLU projections,
activation, gating and all four gradients. PyTorch uses native FP32
autograd. Shapes give rows, contraction width and output width for
products, or tokens, model width and hidden width for training.
Wide is the unrestricted panel pilot with ordinary Go row copies.

| Workers | Mode | Shape | Before | Wide | After | Torch |
|---:|---|---|---:|---:|---:|---:|
| 1 | Training | 32 × 128 × 384 | 0.3472 | 0.2412 | 0.2534 | 0.1297 |
| 1 | Workspace | 32 × 128 × 384 | 0.2616 | 0.1516 | 0.1478 | 0.1310 |
| 1 | Training | 128 × 256 × 768 | 1.7507 | 1.2179 | 1.2184 | 0.7184 |
| 1 | Workspace | 128 × 256 × 768 | 1.5404 | 0.9588 | 0.9375 | 0.7098 |
| 1 | Training | 128 × 512 × 1536 | 5.7117 | 3.8839 | 3.8225 | 1.8684 |
| 1 | Workspace | 128 × 512 × 1536 | 5.2765 | 3.2814 | 3.2377 | 1.8864 |
| 1 | dense | 32 × 128 × 384 | 0.0170 | 0.0146 | 0.0140 | 0.0042 |
| 1 | left | 32 × 128 × 384 | 0.0199 | 0.0143 | 0.0124 | 0.0038 |
| 1 | right | 32 × 128 × 384 | 0.0435 | 0.0178 | 0.0179 | 0.0059 |
| 1 | dense | 128 × 256 × 768 | 0.0975 | 0.0877 | 0.0805 | 0.0391 |
| 1 | left | 128 × 256 × 768 | 0.1267 | 0.0871 | 0.0778 | 0.0377 |
| 1 | right | 128 × 256 × 768 | 0.2240 | 0.1021 | 0.1023 | 0.0505 |
| 1 | dense | 128 × 512 × 1536 | 0.3391 | 0.3314 | 0.3006 | 0.1003 |
| 1 | left | 128 × 512 × 1536 | 0.3782 | 0.3282 | 0.2894 | 0.0938 |
| 1 | right | 128 × 512 × 1536 | 0.7899 | 0.3672 | 0.3784 | 0.1174 |
| 1 | dense | 128 × 1536 × 512 | 0.4596 | 0.3204 | 0.3373 | 0.0939 |
| 1 | left | 128 × 1536 × 512 | 0.5584 | 0.2971 | 0.3096 | 0.0915 |
| 1 | right | 128 × 1536 × 512 | 0.8590 | 0.4028 | 0.4082 | 0.1326 |
| 1 | dense | 256 × 128 × 768 | 0.0784 | 0.0711 | 0.0697 | 0.0444 |
| 1 | left | 256 × 128 × 768 | 0.0937 | 0.0697 | 0.0668 | 0.0421 |
| 1 | right | 256 × 128 × 768 | 0.1345 | 0.0773 | 0.0788 | 0.0489 |
| 1 | dense | 512 × 128 × 1536 | 0.2551 | 0.2424 | 0.2579 | 0.1085 |
| 1 | left | 512 × 128 × 1536 | 0.2945 | 0.2379 | 0.2306 | 0.1066 |
| 1 | right | 512 × 128 × 1536 | 0.3681 | 0.2516 | 0.2580 | 0.1135 |
| 1 | dense | 1536 × 128 × 512 | 0.3000 | 0.2426 | 0.3164 | 0.1069 |
| 1 | left | 1536 × 128 × 512 | 0.4154 | 0.2288 | 0.2282 | 0.1027 |
| 1 | right | 1536 × 128 × 512 | 0.3381 | 0.2513 | 0.2504 | 0.1108 |
| 1 | dense | 512 × 512 × 512 | 0.3788 | 0.3097 | 0.3926 | 0.1199 |
| 1 | left | 512 × 512 × 512 | 0.5269 | 0.2939 | 0.2862 | 0.1128 |
| 1 | right | 512 × 512 × 512 | 0.5201 | 0.3369 | 0.3278 | 0.1326 |
| 1 | dense | 1024 × 256 × 32 | 0.1543 | 0.0728 | 0.1622 | 0.0240 |
| 1 | left | 1024 × 256 × 32 | 0.3084 | 0.0588 | 0.0553 | 0.0152 |
| 1 | right | 1024 × 256 × 32 | 0.1597 | 0.0759 | 0.0726 | 0.0245 |
| 1 | dense | 512 × 512 × 128 | 0.2007 | 0.1164 | 0.2038 | 0.0603 |
| 1 | left | 512 × 512 × 128 | 0.3480 | 0.1015 | 0.0968 | 0.0503 |
| 1 | right | 512 × 512 × 128 | 0.2443 | 0.1266 | 0.1222 | 0.0629 |
| 1 | dense | 32 × 4096 × 128 | 0.2244 | 0.1380 | 0.1323 | 0.0327 |
| 1 | left | 32 × 4096 × 128 | 0.3063 | 0.1241 | 0.1171 | 0.0254 |
| 1 | right | 32 × 4096 × 128 | 0.4405 | 0.1969 | 0.1957 | 0.0631 |
| 1 | dense | 128 × 128 × 4096 | 0.2424 | 0.2787 | 0.2512 | 0.1406 |
| 1 | left | 128 × 128 × 4096 | 0.2603 | 0.2763 | 0.2694 | 0.1350 |
| 1 | right | 128 × 128 × 4096 | 0.5458 | 0.3001 | 0.3036 | 0.1521 |
| 8 | Training | 32 × 128 × 384 | 0.4816 | 0.3401 | 0.3808 | 0.1384 |
| 8 | Workspace | 32 × 128 × 384 | 0.2992 | 0.1694 | 0.1804 | 0.1305 |
| 8 | Training | 128 × 256 × 768 | 1.6985 | 1.2902 | 1.1273 | 0.7717 |
| 8 | Workspace | 128 × 256 × 768 | 1.3559 | 0.7380 | 0.7726 | 0.7629 |
| 8 | Training | 128 × 512 × 1536 | 4.4016 | 3.1902 | 3.2416 | 2.0955 |
| 8 | Workspace | 128 × 512 × 1536 | 3.5209 | 2.0646 | 1.9635 | 1.8991 |
| 8 | dense | 32 × 128 × 384 | 0.0271 | 0.0218 | 0.0207 | 0.0045 |
| 8 | left | 32 × 128 × 384 | 0.0310 | 0.0189 | 0.0168 | 0.0039 |
| 8 | right | 32 × 128 × 384 | 0.0337 | 0.0201 | 0.0214 | 0.0066 |
| 8 | dense | 128 × 256 × 768 | 0.0810 | 0.0719 | 0.0652 | 0.0427 |
| 8 | left | 128 × 256 × 768 | 0.1079 | 0.0634 | 0.0565 | 0.0401 |
| 8 | right | 128 × 256 × 768 | 0.2035 | 0.0699 | 0.0661 | 0.0510 |
| 8 | dense | 128 × 512 × 1536 | 0.1962 | 0.1869 | 0.1816 | 0.0999 |
| 8 | left | 128 × 512 × 1536 | 0.3920 | 0.1760 | 0.1670 | 0.0975 |
| 8 | right | 128 × 512 × 1536 | 0.5598 | 0.1873 | 0.1763 | 0.1176 |
| 8 | dense | 128 × 1536 × 512 | 0.2666 | 0.2154 | 0.2074 | 0.0973 |
| 8 | left | 128 × 1536 × 512 | 0.3955 | 0.1886 | 0.1774 | 0.0928 |
| 8 | right | 128 × 1536 × 512 | 0.7214 | 0.2091 | 0.2041 | 0.1379 |
| 8 | dense | 256 × 128 × 768 | 0.0813 | 0.0616 | 0.0604 | 0.0448 |
| 8 | left | 256 × 128 × 768 | 0.1139 | 0.0606 | 0.0545 | 0.0444 |
| 8 | right | 256 × 128 × 768 | 0.1609 | 0.0625 | 0.0628 | 0.0499 |
| 8 | dense | 512 × 128 × 1536 | 0.1810 | 0.1548 | 0.1840 | 0.1166 |
| 8 | left | 512 × 128 × 1536 | 0.2403 | 0.1510 | 0.1470 | 0.1136 |
| 8 | right | 512 × 128 × 1536 | 0.2975 | 0.1530 | 0.1592 | 0.1167 |
| 8 | dense | 1536 × 128 × 512 | 0.1771 | 0.1763 | 0.1809 | 0.1125 |
| 8 | left | 1536 × 128 × 512 | 0.3385 | 0.1799 | 0.1927 | 0.1087 |
| 8 | right | 1536 × 128 × 512 | 0.2321 | 0.1834 | 0.1837 | 0.1149 |
| 8 | dense | 512 × 512 × 512 | 0.2180 | 0.2255 | 0.2230 | 0.1214 |
| 8 | left | 512 × 512 × 512 | 0.4326 | 0.1849 | 0.2179 | 0.1199 |
| 8 | right | 512 × 512 × 512 | 0.3926 | 0.1936 | 0.1937 | 0.1405 |
| 8 | dense | 1024 × 256 × 32 | 0.0883 | 0.0641 | 0.0837 | 0.0247 |
| 8 | left | 1024 × 256 × 32 | 0.2594 | 0.0537 | 0.0522 | 0.0165 |
| 8 | right | 1024 × 256 × 32 | 0.0940 | 0.0685 | 0.0679 | 0.0249 |
| 8 | dense | 512 × 512 × 128 | 0.1157 | 0.1321 | 0.1152 | 0.0603 |
| 8 | left | 512 × 512 × 128 | 0.2892 | 0.0948 | 0.1158 | 0.0503 |
| 8 | right | 512 × 512 × 128 | 0.1778 | 0.0963 | 0.1031 | 0.0685 |
| 8 | dense | 32 × 4096 × 128 | 0.1589 | 0.1102 | 0.0999 | 0.0360 |
| 8 | left | 32 × 4096 × 128 | 0.2701 | 0.0938 | 0.0832 | 0.0264 |
| 8 | right | 32 × 4096 × 128 | 0.1463 | 0.1204 | 0.1228 | 0.0701 |
| 8 | dense | 128 × 128 × 4096 | 0.1750 | 0.1374 | 0.1711 | 0.1730 |
| 8 | left | 128 × 128 × 4096 | 0.1934 | 0.1316 | 0.1886 | 0.1692 |
| 8 | right | 128 × 128 × 4096 | 0.5620 | 0.1394 | 0.1400 | 0.1622 |

Build with Go 1.27.5. Repeat at the baseline with only
`nn/projection_layout_bench_test.go` copied in, writing to `/tmp/before`.
An optional third binary includes the unrestricted pilot. For the longer
training control, filter to `^BenchmarkSwiGLUWorkspace$/-f32-`, set
steps to 64 and expect six cases per implementation.

```sh
GOEXPERIMENT=simd CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/simd_projection_compare.py /tmp/before /tmp/after
```

[Projection timings and allocations](../internal/benchcompare/leadership/evidence/m2-simd-projection-20270102/timings.csv) · [Long training controls](../internal/benchcompare/leadership/evidence/m2-simd-projection-20270102/training.csv)

## SwiGLU training workspace on Apple M2 Pro, 2027-01-02

Use `nn.NewSwiGLUWorkspace` for repeated CPU training of a fixed
number of rows. Forward and Backward reuse the gate, up and hidden
buffers once their last readers have finished. The result and three
weight gradients remain valid until the next Forward. Backward accepts
an explicit cotangent or seeds ones and optionally computes the input
gradient. Keep the input and weights fixed between Forward and Backward.
Use separate workspaces for concurrent passes and the tape for hooks,
shared parameters or recording.

With an explicit gradient and input gradients enabled, the workspace
retains five hidden matrices, four input-sized matrices and the three
weight gradients. In the largest FP32 fixture this is 13.75 MiB plus
metadata and backend scratch. Using a nil cotangent also retains a
matrix of ones. On eight workers this FP32 case went from 17.06 MB to
2.94 KB allocated per pass after warmup. These figures measure heap
traffic, not peak resident memory.

All 24 workspace medians improved over GoAI's tape by 1.04–1.36×.
GoAI beat the fastest tested PyTorch 2.12.1 CPU variant in three cases,
peaking at 1.74× for 32 × 128 × 384 BF16 on eight workers. PyTorch won
all single-worker cases. On the largest BF16 case with eight workers,
GoAI took 3.417 ms with the workspace versus 3.887 ms with the tape,
and PyTorch took 2.659 ms with FP32 conversion.

Median milliseconds after warmup over eight alternating rounds of four
calls. Shape gives tokens, model width and hidden width. Each call
runs all three projections, SiLU, the gate product and backward for
the input and all three matrices with a nonuniform cotangent. It
excludes optimizer updates. The pilot uses allocating FP32 and FP64
SiLU kernels with a copy to the workspace. The final implementation
writes those results directly. PyTorch uses autograd with native
products or conversion for each matrix product, rounding back to the
original dtype. FP64 inputs are never downcast for the comparison.

| Workers | Type | Shape | Tape | Pilot | Workspace | Torch FP64 | Torch FP32 | Torch native | Tape KB | Workspace KB |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | F16 | 32 × 128 × 384 | 0.4036 | 0.3078 | 0.3024 | 0.2964 | 0.2326 | 2.3688 | 533.31 | 2.44 |
| 1 | F16 | 128 × 256 × 768 | 2.6274 | 2.3709 | 2.3699 | 1.8711 | 0.9514 | 45.0627 | 3023.71 | 2.44 |
| 1 | F16 | 128 × 512 × 1536 | 8.8091 | 8.3899 | 8.3990 | 5.7368 | 2.8513 | 235.3884 | 8397.66 | 2.44 |
| 1 | BF16 | 32 × 128 × 384 | 0.3375 | 0.2987 | 0.2997 | 0.3561 | 0.2569 | 2.2052 | 533.30 | 2.44 |
| 1 | BF16 | 128 × 256 × 768 | 2.4797 | 2.3307 | 2.3357 | 2.2256 | 1.1220 | 41.5943 | 3023.71 | 2.44 |
| 1 | BF16 | 128 × 512 × 1536 | 8.6259 | 8.3383 | 8.3195 | 6.8607 | 3.2946 | 220.3799 | 8397.63 | 2.44 |
| 1 | F32 | 32 × 128 × 384 | 0.4156 | 0.3585 | 0.3531 | 0.2911 | 0.1283 | 0.1289 | 1057.79 | 2.56 |
| 1 | F32 | 128 × 256 × 768 | 2.9488 | 2.7715 | 2.7160 | 1.8119 | 0.6731 | 0.6858 | 6038.87 | 2.94 |
| 1 | F32 | 128 × 512 × 1536 | 10.1099 | 9.5559 | 9.3772 | 5.9273 | 1.8279 | 1.9193 | 16786.80 | 2.94 |
| 1 | F64 | 32 × 128 × 384 | 0.8348 | 0.7643 | 0.7523 | 0.2587 | — | 0.2515 | 2270.17 | 166.38 |
| 1 | F64 | 128 × 256 × 768 | 3.0421 | 2.7885 | 2.7039 | 1.8283 | — | 1.8086 | 12068.09 | 2.82 |
| 1 | F64 | 128 × 512 × 1536 | 10.9102 | 9.8527 | 9.5999 | 5.8157 | — | 5.8049 | 33563.93 | 2.82 |
| 8 | F16 | 32 × 128 × 384 | 0.3683 | 0.2708 | 0.2711 | 0.5410 | 0.4209 | 2.3662 | 578.69 | 55.69 |
| 8 | F16 | 128 × 256 × 768 | 1.5583 | 1.3504 | 1.3547 | 2.0001 | 1.3040 | 42.3206 | 3353.14 | 2.44 |
| 8 | F16 | 128 × 512 × 1536 | 4.3261 | 3.5157 | 3.4342 | 5.4912 | 2.6029 | 226.9607 | 8689.10 | 2.45 |
| 8 | BF16 | 32 × 128 × 384 | 0.2953 | 0.2599 | 0.2609 | 0.5726 | 0.4531 | 2.1052 | 533.28 | 2.44 |
| 8 | BF16 | 128 × 256 × 768 | 1.5837 | 1.3483 | 1.3304 | 2.1272 | 1.3357 | 37.5778 | 3328.51 | 2.45 |
| 8 | BF16 | 128 × 512 × 1536 | 3.8872 | 3.5108 | 3.4167 | 5.6081 | 2.6593 | 206.1596 | 8508.85 | 2.44 |
| 8 | F32 | 32 × 128 × 384 | 0.3794 | 0.3185 | 0.3065 | 0.5267 | 0.1307 | 0.1293 | 1084.41 | 30.93 |
| 8 | F32 | 128 × 256 × 768 | 1.8541 | 1.6419 | 1.5048 | 2.0042 | 0.7422 | 0.7122 | 6253.52 | 2.94 |
| 8 | F32 | 128 × 512 × 1536 | 5.1686 | 4.1675 | 3.8464 | 5.7045 | 1.5970 | 1.6009 | 17058.85 | 2.94 |
| 8 | F64 | 32 × 128 × 384 | 0.7146 | 0.5599 | 0.5467 | 0.2641 | — | 0.2532 | 2365.85 | 175.89 |
| 8 | F64 | 128 × 256 × 768 | 2.3794 | 1.9485 | 1.7725 | 1.4919 | — | 1.4761 | 12646.45 | 2.82 |
| 8 | F64 | 128 × 512 × 1536 | 7.2386 | 5.8464 | 5.5975 | 4.9385 | — | 4.8597 | 33768.39 | 2.82 |

Build with Go 1.27.5. The same binary measures both the tape and the
workspace. To include the pilot, build a second binary with the CPU
backend changes reverted to `ada125bf7` and pass its path last.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/swiglu_workspace_compare.py /tmp/after
```

[Workspace timings and allocations](../internal/benchcompare/leadership/evidence/m2-swiglu-workspace-20270102/timings.csv)

## Direct half panel conversion on Apple M2 Pro, 2027-01-02

The M2 half matrix path now rounds each 16 × 32 FP64 result tile
through FP32 directly into FP16 or BF16 storage. It checks the tile
for NaNs and replays exceptional results through the previous path.
The transpose packer reads four rows of eight half words at once and
widens the transposed values directly into the FP64 input panel.
Other processors retain the existing paths.

Relative to `2e22c6590`, matrix products improved 1.04–1.21×,
complete SwiGLU forward improved 1.04–1.19× and forward plus all
gradients improved 1.06–1.26×. The combined changes improved all
36 medians over both the baseline and the direct-store pilot.
An alternative worker pool slowed the two largest eight-worker
training shapes by roughly 9–13%, so dispatch remains unchanged.

GoAI won all 36 comparisons against native PyTorch 2.12.1 half
products and eight against the fastest tested PyTorch variant.
On the largest eight-worker BF16 training fixture GoAI fell from
4.343 to 4.084 ms. PyTorch took 5.546 ms with FP64 conversion,
2.662 ms with FP32 conversion and 204.348 ms with native half products.
GoAI retains ordered FP64 accumulation. The FP32 path can round
differently.

Median milliseconds after warmup over eight alternating rounds of three
calls. Shape gives tokens, model width and hidden width. MatMul measures
one gate projection. Forward includes all three projections and the
gate activation and product. Training adds backward for the input and
all three weight matrices, excluding the optimizer. Store measures
direct output conversion before adding the transpose packer.

| Workers | Mode | Type | Shape | Before | Store | After | Torch FP64 | Torch FP32 | Torch native |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | MatMul | F16 | 32 × 128 × 384 | 0.0327 | 0.0286 | 0.0271 | 0.0273 | 0.0193 | 0.4696 |
| 1 | Forward | F16 | 32 × 128 × 384 | 0.1054 | 0.0938 | 0.0886 | 0.0924 | 0.0740 | 1.4265 |
| 1 | Training | F16 | 32 × 128 × 384 | 0.5045 | 0.4512 | 0.4019 | 0.2879 | 0.2222 | 2.3739 |
| 1 | MatMul | F16 | 128 × 256 × 768 | 0.2747 | 0.2530 | 0.2404 | 0.2427 | 0.0859 | 7.6839 |
| 1 | Forward | F16 | 128 × 256 × 768 | 0.9378 | 0.8702 | 0.8316 | 0.8133 | 0.3676 | 30.6803 |
| 1 | Training | F16 | 128 × 256 × 768 | 3.1138 | 2.8410 | 2.6078 | 1.8569 | 0.9556 | 44.7921 |
| 1 | MatMul | F16 | 128 × 512 × 1536 | 0.9008 | 0.8469 | 0.8319 | 0.5754 | 0.2937 | 57.8329 |
| 1 | Forward | F16 | 128 × 512 × 1536 | 2.8252 | 2.6700 | 2.6078 | 2.1933 | 1.1305 | 175.7783 |
| 1 | Training | F16 | 128 × 512 × 1536 | 10.4236 | 9.4434 | 8.8015 | 5.7539 | 2.8705 | 232.2659 |
| 1 | MatMul | BF16 | 32 × 128 × 384 | 0.0303 | 0.0267 | 0.0254 | 0.0309 | 0.0198 | 0.4707 |
| 1 | Forward | BF16 | 32 × 128 × 384 | 0.0948 | 0.0874 | 0.0818 | 0.1062 | 0.0815 | 1.4297 |
| 1 | Training | BF16 | 32 × 128 × 384 | 0.4220 | 0.3760 | 0.3338 | 0.3478 | 0.2462 | 2.2002 |
| 1 | MatMul | BF16 | 128 × 256 × 768 | 0.2675 | 0.2424 | 0.2357 | 0.2382 | 0.0953 | 7.6823 |
| 1 | Forward | BF16 | 128 × 256 × 768 | 0.8470 | 0.7749 | 0.7457 | 0.8748 | 0.4113 | 30.3390 |
| 1 | Training | BF16 | 128 × 256 × 768 | 2.9544 | 2.7066 | 2.4817 | 2.2358 | 1.1129 | 41.4368 |
| 1 | MatMul | BF16 | 128 × 512 × 1536 | 0.8907 | 0.8342 | 0.8165 | 0.6606 | 0.3010 | 57.8291 |
| 1 | Forward | BF16 | 128 × 512 × 1536 | 2.7270 | 2.5934 | 2.5191 | 2.3963 | 1.2240 | 175.7521 |
| 1 | Training | BF16 | 128 × 512 × 1536 | 10.3358 | 9.2929 | 8.6738 | 6.8131 | 3.2980 | 218.1919 |
| 8 | MatMul | F16 | 32 × 128 × 384 | 0.0312 | 0.0291 | 0.0274 | 0.0654 | 0.0483 | 0.4589 |
| 8 | Forward | F16 | 32 × 128 × 384 | 0.1092 | 0.1085 | 0.1038 | 0.2041 | 0.1603 | 1.3880 |
| 8 | Training | F16 | 32 × 128 × 384 | 0.4235 | 0.4235 | 0.3898 | 0.5438 | 0.4200 | 2.3629 |
| 8 | MatMul | F16 | 128 × 256 × 768 | 0.1608 | 0.1547 | 0.1454 | 0.2352 | 0.1351 | 7.6786 |
| 8 | Forward | F16 | 128 × 256 × 768 | 0.5872 | 0.5416 | 0.5292 | 0.7899 | 0.4976 | 30.1909 |
| 8 | Training | F16 | 128 × 256 × 768 | 1.7503 | 1.6384 | 1.5802 | 1.9928 | 1.2911 | 42.1571 |
| 8 | MatMul | F16 | 128 × 512 × 1536 | 0.3854 | 0.3822 | 0.3710 | 0.5410 | 0.2669 | 57.8182 |
| 8 | Forward | F16 | 128 × 512 × 1536 | 1.2917 | 1.2536 | 1.2420 | 1.7496 | 0.9694 | 175.7334 |
| 8 | Training | F16 | 128 × 512 × 1536 | 4.5493 | 4.4010 | 4.2522 | 5.4712 | 2.5642 | 223.0678 |
| 8 | MatMul | BF16 | 32 × 128 × 384 | 0.0268 | 0.0271 | 0.0240 | 0.0653 | 0.0478 | 0.4580 |
| 8 | Forward | BF16 | 32 × 128 × 384 | 0.1052 | 0.1023 | 0.0939 | 0.2164 | 0.1682 | 1.3906 |
| 8 | Training | BF16 | 32 × 128 × 384 | 0.3677 | 0.3421 | 0.3151 | 0.5687 | 0.4568 | 2.0878 |
| 8 | MatMul | BF16 | 128 × 256 × 768 | 0.1542 | 0.1446 | 0.1351 | 0.2401 | 0.1367 | 7.6679 |
| 8 | Forward | BF16 | 128 × 256 × 768 | 0.5501 | 0.5365 | 0.5045 | 0.8195 | 0.5190 | 30.0934 |
| 8 | Training | BF16 | 128 × 256 × 768 | 1.6643 | 1.5994 | 1.5182 | 2.1083 | 1.3466 | 37.3000 |
| 8 | MatMul | BF16 | 128 × 512 × 1536 | 0.3923 | 0.3744 | 0.3669 | 0.5443 | 0.2642 | 57.8299 |
| 8 | Forward | BF16 | 128 × 512 × 1536 | 1.2582 | 1.2341 | 1.2073 | 1.7784 | 0.9944 | 175.9063 |
| 8 | Training | BF16 | 128 × 512 × 1536 | 4.3431 | 4.1860 | 4.0837 | 5.5464 | 2.6618 | 204.3483 |

Build the final binary with Go 1.27.5. Repeat at the baseline for
`/tmp/before` and with the new transpose branch disabled in
`packHalfAMX` for `/tmp/store`.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/half_projection_compare.py /tmp/before /tmp/store /tmp/after
```

[Half panel timings and allocations](../internal/benchcompare/leadership/evidence/m2-half-panels-20270102/timings.csv)

## Half projection training on Apple M2 Pro, 2027-01-02

FP16 and BF16 rank-two matrix multiplication now runs on the CPU and
reference backends. This enables a complete half-precision SwiGLU
feed-forward layer with gradients for the input and all three projection
matrices. The previous revision `366fc4bd1` had no half MatMul kernel.

The portable path widens bounded panels and keeps FP64 accumulators in
feature order across panel boundaries. ARM64 reuses the 4 × 8 NEON
tile. On supported physical M2 machines, eligible shapes pack directly
for the existing 16 × 32 FP64 AMX kernel. The left panel is limited to
16 MiB per loan, with separate right panels per worker. Transposed
gradient products use the source strides. Exceptional NaN results
replay scalar arithmetic. Output rounding matches the reference.

GoAI beat native PyTorch 2.12.1 CPU half products in all 36 cases.
However, converting each product's inputs to FP32 and rounding its
output back to half was faster than native PyTorch in every case.
Against the fastest tested PyTorch variant, GoAI won five of 36 cases,
including one of 12 training cases. On eight workers the largest BF16
training case took 4.349 ms in GoAI, 207.799 ms with PyTorch native
half, 5.560 ms with FP64 conversion and 2.655 ms with FP32 conversion.
FP32 accumulation can change results through cancellation.

Median milliseconds after warmup over eight alternating rounds of three
calls. Shape gives tokens, model width and hidden width. MatMul measures
one gate projection. Forward measures both input projections, SiLU,
the gate product and the down projection. Training adds backward with
a nonuniform cotangent and all four gradients. It excludes optimizer
updates. The panel pilot uses portable FP64 accumulation. NEON uses
the existing ARM64 tile. Packed uses AMX with staged input conversion.
Direct packing improved the packed pilot in all 36 measurements.

| Workers | Mode | Type | Shape | Panel | NEON | Packed | GoAI | Torch FP64 | Torch FP32 | Torch native |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | MatMul | F16 | 32 × 128 × 384 | 0.2022 | 0.1130 | 0.0501 | 0.0318 | 0.0273 | 0.0193 | 0.4705 |
| 1 | Forward | F16 | 32 × 128 × 384 | 0.5853 | 0.3378 | 0.1516 | 0.1029 | 0.0983 | 0.0737 | 1.4291 |
| 1 | Training | F16 | 32 × 128 × 384 | 1.9432 | 1.2364 | 0.5760 | 0.5069 | 0.2872 | 0.2254 | 2.3769 |
| 1 | MatMul | F16 | 128 × 256 × 768 | 2.7056 | 1.4842 | 0.3350 | 0.2787 | 0.2415 | 0.0874 | 7.6820 |
| 1 | Forward | F16 | 128 × 256 × 768 | 8.2931 | 4.5375 | 1.1252 | 0.9513 | 0.8288 | 0.3692 | 30.8290 |
| 1 | Training | F16 | 128 × 256 × 768 | 25.3822 | 14.6271 | 3.5146 | 3.1811 | 1.8831 | 0.9670 | 45.0591 |
| 1 | MatMul | F16 | 128 × 512 × 1536 | 11.0560 | 5.7211 | 1.1297 | 0.9200 | 0.5831 | 0.2930 | 59.4438 |
| 1 | Forward | F16 | 128 × 512 × 1536 | 33.1593 | 17.4551 | 3.4829 | 2.8880 | 2.2159 | 1.1413 | 180.6706 |
| 1 | Training | F16 | 128 × 512 × 1536 | 101.0907 | 57.2368 | 11.5698 | 10.6484 | 5.7820 | 2.9213 | 237.0981 |
| 1 | MatMul | BF16 | 32 × 128 × 384 | 0.1998 | 0.1102 | 0.0454 | 0.0306 | 0.0307 | 0.0201 | 0.4718 |
| 1 | Forward | BF16 | 32 × 128 × 384 | 0.5784 | 0.3313 | 0.1394 | 0.0959 | 0.1084 | 0.0814 | 1.4322 |
| 1 | Training | BF16 | 32 × 128 × 384 | 1.8911 | 1.1958 | 0.4913 | 0.4289 | 0.3641 | 0.2573 | 2.2030 |
| 1 | MatMul | BF16 | 128 × 256 × 768 | 2.6923 | 1.4796 | 0.3231 | 0.2722 | 0.2404 | 0.0960 | 7.6888 |
| 1 | Forward | BF16 | 128 × 256 × 768 | 8.1805 | 4.4709 | 1.0070 | 0.8514 | 0.8883 | 0.4174 | 30.8466 |
| 1 | Training | BF16 | 128 × 256 × 768 | 25.1511 | 14.4835 | 3.2968 | 3.0060 | 2.2447 | 1.1281 | 41.7070 |
| 1 | MatMul | BF16 | 128 × 512 × 1536 | 10.9708 | 5.7479 | 1.0921 | 0.9012 | 0.6424 | 0.3082 | 59.4805 |
| 1 | Forward | BF16 | 128 × 512 × 1536 | 32.8709 | 17.3600 | 3.3484 | 2.7790 | 2.4037 | 1.2385 | 180.7324 |
| 1 | Training | BF16 | 128 × 512 × 1536 | 100.4344 | 56.4812 | 11.3345 | 10.5634 | 6.9774 | 3.3745 | 222.6061 |
| 8 | MatMul | F16 | 32 × 128 × 384 | 0.0949 | 0.0648 | 0.0400 | 0.0318 | 0.0691 | 0.0482 | 0.4714 |
| 8 | Forward | F16 | 32 × 128 × 384 | 0.4126 | 0.2700 | 0.1375 | 0.1072 | 0.2075 | 0.1625 | 1.4280 |
| 8 | Training | F16 | 32 × 128 × 384 | 1.3348 | 0.9774 | 0.4925 | 0.4365 | 0.5557 | 0.4170 | 2.4090 |
| 8 | MatMul | F16 | 128 × 256 × 768 | 0.5575 | 0.3261 | 0.1698 | 0.1611 | 0.2362 | 0.1313 | 7.6811 |
| 8 | Forward | F16 | 128 × 256 × 768 | 1.9753 | 1.1257 | 0.6275 | 0.5809 | 0.7979 | 0.4949 | 30.8164 |
| 8 | Training | F16 | 128 × 256 × 768 | 5.7092 | 3.5995 | 1.8010 | 1.7365 | 2.0192 | 1.2921 | 43.1243 |
| 8 | MatMul | F16 | 128 × 512 × 1536 | 1.6195 | 0.8744 | 0.4156 | 0.3943 | 0.5365 | 0.2653 | 59.4567 |
| 8 | Forward | F16 | 128 × 512 × 1536 | 4.9253 | 2.6726 | 1.3313 | 1.3074 | 1.7553 | 0.9847 | 180.6776 |
| 8 | Training | F16 | 128 × 512 × 1536 | 15.0583 | 8.9411 | 4.7527 | 4.5697 | 5.4493 | 2.6069 | 228.6677 |
| 8 | MatMul | BF16 | 32 × 128 × 384 | 0.0943 | 0.0654 | 0.0335 | 0.0282 | 0.0676 | 0.0511 | 0.4701 |
| 8 | Forward | BF16 | 32 × 128 × 384 | 0.4060 | 0.2584 | 0.1260 | 0.1035 | 0.2191 | 0.1689 | 1.4310 |
| 8 | Training | BF16 | 32 × 128 × 384 | 1.3170 | 0.9129 | 0.4044 | 0.3613 | 0.5839 | 0.4498 | 2.0992 |
| 8 | MatMul | BF16 | 128 × 256 × 768 | 0.5553 | 0.4015 | 0.1618 | 0.1521 | 0.2445 | 0.1364 | 7.6838 |
| 8 | Forward | BF16 | 128 × 256 × 768 | 1.9507 | 1.1414 | 0.5752 | 0.5485 | 0.8146 | 0.5126 | 30.8547 |
| 8 | Training | BF16 | 128 × 256 × 768 | 5.8073 | 3.5624 | 1.7467 | 1.6532 | 2.1119 | 1.3262 | 38.0063 |
| 8 | MatMul | BF16 | 128 × 512 × 1536 | 1.6002 | 0.8612 | 0.4066 | 0.3783 | 0.5458 | 0.2710 | 59.4709 |
| 8 | Forward | BF16 | 128 × 512 × 1536 | 4.8227 | 2.6466 | 1.3145 | 1.2351 | 1.7838 | 0.9968 | 180.6399 |
| 8 | Training | BF16 | 128 × 512 × 1536 | 14.8909 | 8.8433 | 4.5090 | 4.3487 | 5.5600 | 2.6549 | 207.7991 |

Build with Go 1.27.5. To include the intermediate pilots, pass their
binary paths in panel, NEON, packed order before the final binary.
The NEON pilot disables halfAMX. The panel pilot additionally calls
gemmF64Band directly. The packed pilot skips the direct lane conversion
in packHalfAMX.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/half_projection_compare.py /tmp/after
```

[Half projection trials and allocations](../internal/benchcompare/leadership/evidence/m2-half-projection-20270102/timings.csv)

## Half activation gates on Apple M2 Pro, 2027-01-02

The CPU and reference backends now support FP16 and BF16 SiLU, exact
erf-based GELU and their backward operations. CPU also supports
caller-owned outputs. Revision `046ae6721` had no half kernels for
these operations. The reference column uses the scalar formulas with
the new registrations. The scalar CPU pilot uses parallel typed loops.

The CPU builds a separate table per format and operation on demand.
Each input bit pattern has its own entry. Forward stores rounded words.
SiLU backward keeps two FP64 factors to preserve the order of the
multiplications with the upstream gradient. GELU backward keeps the
FP64 derivative. Ambiguous NaN pairs replay through the registered
reference kernel to preserve payloads across compiler builds. All tables together retain 3.5 MiB. Inputs below 512
elements and mixed-format gradients use the direct scalar loop.

On 128 × 16 inputs with eight workers, first-call medians over six
fresh processes ranged from 0.132 to 0.532 ms, including initialization.
Serial initialization measured 0.372–1.288 ms. The warm comparison
below excludes table construction. Results for one-off small calls
can therefore differ substantially.

GoAI won 42 of 48 warm comparisons against PyTorch 2.12.1 CPU, with
a peak 4.30× lead. In a separate 96-call control on 256 × 2,048 inputs,
GoAI won 10 of 16 comparisons. All six losses were on eight workers.
PyTorch took 0.376 ms for FP16 SwiGLU versus 0.510 ms for GoAI.

Median milliseconds per call over eight alternating rounds of four
calls after one warmup. SiLU and GELU measure forward only. SwiGLU
and GEGLU measure activation, multiplication by a separate up tensor,
and gradients for both inputs with a nonuniform cotangent. The gate
and up projections and final matrix multiplication are excluded.

| Workers | Gate | Type | Shape | Reference | Scalar CPU | Table CPU | Torch |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | SiLU | F16 | 128 × 16 | 0.06852 | 0.02792 | 0.00184 | 0.00353 |
| 1 | GELU | F16 | 128 × 16 | 0.07880 | 0.04113 | 0.00140 | 0.00324 |
| 1 | SwiGLU | F16 | 128 × 16 | 0.12120 | 0.05779 | 0.00746 | 0.02665 |
| 1 | GEGLU | F16 | 128 × 16 | 0.16703 | 0.10349 | 0.00775 | 0.02561 |
| 1 | SiLU | F16 | 128 × 512 | 2.17863 | 0.82026 | 0.03218 | 0.06946 |
| 1 | GELU | F16 | 128 × 512 | 2.54005 | 1.18187 | 0.03244 | 0.07046 |
| 1 | SwiGLU | F16 | 128 × 512 | 4.06746 | 1.75775 | 0.18033 | 0.18459 |
| 1 | GEGLU | F16 | 128 × 512 | 5.48990 | 3.02949 | 0.14721 | 0.23842 |
| 1 | SiLU | F16 | 256 × 2048 | 18.84226 | 6.56096 | 0.28388 | 0.55460 |
| 1 | GELU | F16 | 256 × 2048 | 22.38586 | 9.48778 | 0.25815 | 0.56109 |
| 1 | SwiGLU | F16 | 256 × 2048 | 32.18321 | 13.94933 | 1.10321 | 1.34092 |
| 1 | GEGLU | F16 | 256 × 2048 | 43.34106 | 24.34059 | 0.90216 | 1.76178 |
| 1 | SiLU | BF16 | 128 × 16 | 0.06324 | 0.02616 | 0.00150 | 0.00355 |
| 1 | GELU | BF16 | 128 × 16 | 0.07543 | 0.03960 | 0.00142 | 0.00343 |
| 1 | SwiGLU | BF16 | 128 × 16 | 0.11499 | 0.05619 | 0.00586 | 0.02520 |
| 1 | GEGLU | BF16 | 128 × 16 | 0.16064 | 0.10136 | 0.00627 | 0.02617 |
| 1 | SiLU | BF16 | 128 × 512 | 2.50379 | 0.81566 | 0.03090 | 0.07986 |
| 1 | GELU | BF16 | 128 × 512 | 2.91132 | 1.16656 | 0.03062 | 0.08036 |
| 1 | SwiGLU | BF16 | 128 × 512 | 3.93007 | 1.74456 | 0.12255 | 0.22636 |
| 1 | GEGLU | BF16 | 128 × 512 | 5.35071 | 3.02322 | 0.10436 | 0.28215 |
| 1 | SiLU | BF16 | 256 × 2048 | 17.91752 | 6.57143 | 0.23942 | 0.63548 |
| 1 | GELU | BF16 | 256 × 2048 | 21.86005 | 9.36359 | 0.23914 | 0.63838 |
| 1 | SwiGLU | BF16 | 256 × 2048 | 30.77828 | 13.84035 | 0.96439 | 1.67791 |
| 1 | GEGLU | BF16 | 256 × 2048 | 42.20854 | 24.19695 | 0.89160 | 2.12958 |
| 8 | SiLU | F16 | 128 × 16 | 0.06715 | 0.02839 | 0.00256 | 0.00348 |
| 8 | GELU | F16 | 128 × 16 | 0.08367 | 0.04289 | 0.00247 | 0.00317 |
| 8 | SwiGLU | F16 | 128 × 16 | 0.12257 | 0.06128 | 0.01179 | 0.02661 |
| 8 | GEGLU | F16 | 128 × 16 | 0.17135 | 0.10808 | 0.00928 | 0.02505 |
| 8 | SiLU | F16 | 128 × 512 | 2.10790 | 0.18778 | 0.02370 | 0.06623 |
| 8 | GELU | F16 | 128 × 512 | 2.40525 | 0.22938 | 0.02349 | 0.04760 |
| 8 | SwiGLU | F16 | 128 × 512 | 3.78006 | 0.49840 | 0.14853 | 0.27680 |
| 8 | GEGLU | F16 | 128 × 512 | 5.13234 | 0.65939 | 0.13194 | 0.27036 |
| 8 | SiLU | F16 | 256 × 2048 | 16.44827 | 1.02876 | 0.11247 | 0.11125 |
| 8 | GELU | F16 | 256 × 2048 | 19.42361 | 1.42496 | 0.12797 | 0.11193 |
| 8 | SwiGLU | F16 | 256 × 2048 | 29.69865 | 2.45705 | 0.53866 | 0.39325 |
| 8 | GEGLU | F16 | 256 × 2048 | 40.41893 | 3.79067 | 0.52284 | 0.44754 |
| 8 | SiLU | BF16 | 128 × 16 | 0.06233 | 0.02950 | 0.00224 | 0.00348 |
| 8 | GELU | BF16 | 128 × 16 | 0.08395 | 0.04343 | 0.00200 | 0.00336 |
| 8 | SwiGLU | BF16 | 128 × 16 | 0.11508 | 0.06239 | 0.00945 | 0.02579 |
| 8 | GEGLU | BF16 | 128 × 16 | 0.16576 | 0.10580 | 0.00965 | 0.02636 |
| 8 | SiLU | BF16 | 128 × 512 | 2.09040 | 0.17981 | 0.02189 | 0.07079 |
| 8 | GELU | BF16 | 128 × 512 | 2.40458 | 0.22932 | 0.02267 | 0.04804 |
| 8 | SwiGLU | BF16 | 128 × 512 | 3.67750 | 0.47256 | 0.10488 | 0.27719 |
| 8 | GEGLU | BF16 | 128 × 512 | 5.04620 | 0.66644 | 0.11372 | 0.28802 |
| 8 | SiLU | BF16 | 256 × 2048 | 16.82852 | 1.01981 | 0.11414 | 0.12219 |
| 8 | GELU | BF16 | 256 × 2048 | 19.47795 | 1.39134 | 0.09595 | 0.12121 |
| 8 | SwiGLU | BF16 | 256 × 2048 | 29.17296 | 2.37132 | 0.55984 | 0.44272 |
| 8 | GEGLU | BF16 | 256 × 2048 | 40.07696 | 3.96158 | 0.54532 | 0.49795 |

Build with Go 1.27.5. For `/tmp/ref`, repeat at the baseline with
only the new registrations in `backend/ref/elementwise.go` and
`nn/half_gate_bench_test.go`. For the optional third binary, route
all half activations through scalarWrite. To repeat the longer
control, remove the reference arm, filter to `256x2048`, set steps
to 96 and expect eight cases. Measure each cold case separately
in a new process, replacing the example filter as needed. The serial
initialization pilot constructs the same tables on one goroutine.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/half_gate_compare.py /tmp/ref /tmp/after
GOAI_BENCH_COLD=1 GOMAXPROCS=8 /tmp/after -test.run='^$' -test.bench='^BenchmarkHalfGate$/^SwiGLU-f16-128x16$' -test.benchtime=1x
```

[Warm trials](../internal/benchcompare/leadership/evidence/m2-half-gate-20270102/timings.csv) · [Large controls](../internal/benchcompare/leadership/evidence/m2-half-gate-20270102/large.csv) · [First calls](../internal/benchcompare/leadership/evidence/m2-half-gate-20270102/cold.csv)

## Reusable channel outputs on Apple M2 Pro, 2027-01-02

CPU ExecuteInto now writes multiplication and addition into dense
caller-owned outputs for FP16, BF16, FP32 and FP64. It snapshots
overlapping sources when a write could clobber unread values, including
independently wrapped FP32 slices. Half inputs sharing the destination
also need a snapshot for NaN replay. General broadcasts and strided
views can still require temporary storage. Darwin ARM64 reuses aligned
half channel vectors across rows.

The same output buffer can serve successive training steps once each
tape has finished. Use distinct inputs and output while recording so
backward can read the original values. Without a tape, CPU Dropout and
DropPath reuse the fresh FP32 or FP64 mask as the output.

Against `b409369e4`, preallocated forward operations improved
1.63–5.87×, taped channel training improved 1.21–3.28× and unrecorded
dropout improved 1.03–1.18×. On eight workers, scaling a 512 × 2,048
FP32 matrix and computing the channel gradient fell from 0.376 to
0.148 ms and from 4.20 MB to 9.4 KB allocated per call.

GoAI won 52 of 72 forward comparisons, 21 of 24 training cases and
11 of 12 dropout cases against PyTorch 2.12.1 CPU. The largest training
lead was 9.54× for 4,096 × 16 FP32 on eight workers. PyTorch won two
single-worker FP16 training cases and the largest single-worker FP64
training case. Scale, Bias and Mask reuse outputs in both libraries.
Train uses GoAI's recorded ExecuteInto and PyTorch's allocating
autograd multiplication, since out= does not support autograd.
Both compute only the channel gradient with the same nonuniform
cotangent. Dropout uses the standard forward API in each library.

Median milliseconds per call over eight alternating rounds of 16
calls. Scale multiplies by a vector, Mask by an equal-shaped tensor
and Bias adds a vector. Direct is the initial destination kernel
before shape and half-row optimizations and automatic mask reuse.

| Workers | Mode | Type | Shape | Drop | Before | Direct | After | Torch |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | Scale | F16 | 4096 × 16 | — | 0.02016 | 0.00827 | 0.00682 | 0.00583 |
| 1 | Mask | F16 | 4096 × 16 | — | 0.01087 | 0.00641 | 0.00640 | 0.00448 |
| 1 | Bias | F16 | 4096 × 16 | — | 0.01154 | 0.00736 | 0.00645 | 0.00565 |
| 1 | Train | F16 | 4096 × 16 | — | 0.02940 | 0.02473 | 0.02361 | 0.02651 |
| 1 | Scale | F16 | 1024 × 512 | — | 0.13048 | 0.05026 | 0.04861 | 0.02180 |
| 1 | Mask | F16 | 1024 × 512 | — | 0.10511 | 0.04800 | 0.04852 | 0.03111 |
| 1 | Bias | F16 | 1024 × 512 | — | 0.10343 | 0.04916 | 0.04831 | 0.02366 |
| 1 | Train | F16 | 1024 × 512 | — | 0.23110 | 0.17267 | 0.17377 | 0.09656 |
| 1 | Scale | F16 | 512 × 2048 | — | 0.20432 | 0.09982 | 0.09870 | 0.04469 |
| 1 | Mask | F16 | 512 × 2048 | — | 0.18982 | 0.09821 | 0.09792 | 0.06178 |
| 1 | Bias | F16 | 512 × 2048 | — | 0.17978 | 0.09971 | 0.09840 | 0.04646 |
| 1 | Train | F16 | 512 × 2048 | — | 0.43543 | 0.35457 | 0.35280 | 0.18857 |
| 1 | Scale | BF16 | 4096 × 16 | — | 0.01125 | 0.00727 | 0.00625 | 0.01331 |
| 1 | Mask | BF16 | 4096 × 16 | — | 0.01016 | 0.00621 | 0.00624 | 0.01158 |
| 1 | Bias | BF16 | 4096 × 16 | — | 0.01098 | 0.00739 | 0.00626 | 0.02501 |
| 1 | Train | BF16 | 4096 × 16 | — | 0.02652 | 0.02269 | 0.02199 | 0.04036 |
| 1 | Scale | BF16 | 1024 × 512 | — | 0.11227 | 0.05042 | 0.04877 | 0.08801 |
| 1 | Mask | BF16 | 1024 × 512 | — | 0.10076 | 0.04854 | 0.04870 | 0.08806 |
| 1 | Bias | BF16 | 1024 × 512 | — | 0.10246 | 0.05025 | 0.04882 | 0.18502 |
| 1 | Train | BF16 | 1024 × 512 | — | 0.22023 | 0.16709 | 0.16539 | 0.22017 |
| 1 | Scale | BF16 | 512 × 2048 | — | 0.19024 | 0.10009 | 0.09852 | 0.17730 |
| 1 | Mask | BF16 | 512 × 2048 | — | 0.18264 | 0.09765 | 0.09774 | 0.17605 |
| 1 | Bias | BF16 | 512 × 2048 | — | 0.17876 | 0.09983 | 0.09838 | 0.37088 |
| 1 | Train | BF16 | 512 × 2048 | — | 0.41551 | 0.33469 | 0.33317 | 0.43634 |
| 1 | Scale | F32 | 4096 × 16 | — | 0.02221 | 0.00566 | 0.00546 | 0.00834 |
| 1 | Mask | F32 | 4096 × 16 | — | 0.02346 | 0.00783 | 0.00784 | 0.00830 |
| 1 | Bias | F32 | 4096 × 16 | — | 0.02131 | 0.00552 | 0.00538 | 0.00866 |
| 1 | Train | F32 | 4096 × 16 | — | 0.02809 | 0.01221 | 0.01205 | 0.03248 |
| 1 | Scale | F32 | 1024 × 512 | — | 0.14277 | 0.04173 | 0.04160 | 0.04269 |
| 1 | Mask | F32 | 1024 × 512 | — | 0.14547 | 0.06122 | 0.06150 | 0.06160 |
| 1 | Bias | F32 | 1024 × 512 | — | 0.12242 | 0.04152 | 0.04160 | 0.04628 |
| 1 | Train | F32 | 1024 × 512 | — | 0.19705 | 0.11123 | 0.11114 | 0.14922 |
| 1 | Scale | F32 | 512 × 2048 | — | 0.33167 | 0.08440 | 0.08367 | 0.08634 |
| 1 | Mask | F32 | 512 × 2048 | — | 0.31604 | 0.12298 | 0.12290 | 0.12312 |
| 1 | Bias | F32 | 512 × 2048 | — | 0.26875 | 0.08301 | 0.08305 | 0.09244 |
| 1 | Train | F32 | 512 × 2048 | — | 0.45833 | 0.25105 | 0.25115 | 0.31026 |
| 1 | Scale | F64 | 4096 × 16 | — | 0.05326 | 0.01088 | 0.01081 | 0.01351 |
| 1 | Mask | F64 | 4096 × 16 | — | 0.05428 | 0.01568 | 0.01551 | 0.01596 |
| 1 | Bias | F64 | 4096 × 16 | — | 0.04886 | 0.01081 | 0.01051 | 0.01430 |
| 1 | Train | F64 | 4096 × 16 | — | 0.06452 | 0.02543 | 0.02510 | 0.05002 |
| 1 | Scale | F64 | 1024 × 512 | — | 0.30684 | 0.08363 | 0.08336 | 0.08895 |
| 1 | Mask | F64 | 1024 × 512 | — | 0.31422 | 0.12337 | 0.12297 | 0.12310 |
| 1 | Bias | F64 | 1024 × 512 | — | 0.26827 | 0.08347 | 0.08355 | 0.09465 |
| 1 | Train | F64 | 1024 × 512 | — | 0.46929 | 0.27288 | 0.26984 | 0.30396 |
| 1 | Scale | F64 | 512 × 2048 | — | 0.69425 | 0.16840 | 0.16781 | 0.17141 |
| 1 | Mask | F64 | 512 × 2048 | — | 0.66824 | 0.27441 | 0.27031 | 0.28804 |
| 1 | Bias | F64 | 512 × 2048 | — | 0.54535 | 0.16690 | 0.16680 | 0.18263 |
| 1 | Train | F64 | 512 × 2048 | — | 1.37234 | 0.89310 | 0.90684 | 0.74386 |
| 1 | Dropout | F32 | 4096 × 16 | 10% | 0.19845 | 0.19943 | 0.17816 | 0.19765 |
| 1 | Dropout | F32 | 1024 × 512 | 10% | 1.43549 | 1.44401 | 1.38945 | 1.55722 |
| 1 | Dropout | F32 | 1024 × 512 | 50% | 1.43450 | 1.43473 | 1.38200 | 1.55789 |
| 1 | Dropout | F64 | 4096 × 16 | 10% | 0.25148 | 0.25167 | 0.21307 | 0.21121 |
| 1 | Dropout | F64 | 1024 × 512 | 10% | 1.65407 | 1.65633 | 1.56746 | 1.67543 |
| 1 | Dropout | F64 | 1024 × 512 | 50% | 1.62460 | 1.61779 | 1.55353 | 1.67648 |
| 8 | Scale | F16 | 4096 × 16 | — | 0.01690 | 0.00738 | 0.00562 | 0.03215 |
| 8 | Mask | F16 | 4096 × 16 | — | 0.01083 | 0.00514 | 0.00507 | 0.03044 |
| 8 | Bias | F16 | 4096 × 16 | — | 0.01127 | 0.00635 | 0.00496 | 0.03118 |
| 8 | Train | F16 | 4096 × 16 | — | 0.02937 | 0.02545 | 0.02360 | 0.12499 |
| 8 | Scale | F16 | 1024 × 512 | — | 0.12094 | 0.03241 | 0.03241 | 0.04065 |
| 8 | Mask | F16 | 1024 × 512 | — | 0.10712 | 0.03189 | 0.03489 | 0.03931 |
| 8 | Bias | F16 | 1024 × 512 | — | 0.10719 | 0.03137 | 0.03115 | 0.03993 |
| 8 | Train | F16 | 1024 × 512 | — | 0.18523 | 0.09429 | 0.09414 | 0.14525 |
| 8 | Scale | F16 | 512 × 2048 | — | 0.17670 | 0.05344 | 0.05172 | 0.05105 |
| 8 | Mask | F16 | 512 × 2048 | — | 0.17854 | 0.05131 | 0.05209 | 0.05117 |
| 8 | Bias | F16 | 512 × 2048 | — | 0.16988 | 0.05183 | 0.05152 | 0.05185 |
| 8 | Train | F16 | 512 × 2048 | — | 0.28017 | 0.14091 | 0.14190 | 0.17122 |
| 8 | Scale | BF16 | 4096 × 16 | — | 0.01233 | 0.00669 | 0.00535 | 0.03361 |
| 8 | Mask | BF16 | 4096 × 16 | — | 0.01040 | 0.00503 | 0.00518 | 0.03324 |
| 8 | Bias | BF16 | 4096 × 16 | — | 0.01086 | 0.00643 | 0.00482 | 0.03998 |
| 8 | Train | BF16 | 4096 × 16 | — | 0.02803 | 0.02345 | 0.02255 | 0.12646 |
| 8 | Scale | BF16 | 1024 × 512 | — | 0.10524 | 0.03359 | 0.03240 | 0.05088 |
| 8 | Mask | BF16 | 1024 × 512 | — | 0.10463 | 0.03170 | 0.03182 | 0.05062 |
| 8 | Bias | BF16 | 1024 × 512 | — | 0.10602 | 0.03204 | 0.03175 | 0.07402 |
| 8 | Train | BF16 | 1024 × 512 | — | 0.18715 | 0.09377 | 0.09361 | 0.16277 |
| 8 | Scale | BF16 | 512 × 2048 | — | 0.16967 | 0.05243 | 0.05068 | 0.06981 |
| 8 | Mask | BF16 | 512 × 2048 | — | 0.17831 | 0.05121 | 0.05300 | 0.07010 |
| 8 | Bias | BF16 | 512 × 2048 | — | 0.17084 | 0.05140 | 0.05139 | 0.12288 |
| 8 | Train | BF16 | 512 × 2048 | — | 0.26702 | 0.13921 | 0.13897 | 0.21967 |
| 8 | Scale | F32 | 4096 × 16 | — | 0.03401 | 0.00619 | 0.00600 | 0.03223 |
| 8 | Mask | F32 | 4096 × 16 | — | 0.02944 | 0.00652 | 0.00639 | 0.03161 |
| 8 | Bias | F32 | 4096 × 16 | — | 0.02953 | 0.00515 | 0.00550 | 0.03201 |
| 8 | Train | F32 | 4096 × 16 | — | 0.04163 | 0.01352 | 0.01268 | 0.12093 |
| 8 | Scale | F32 | 1024 × 512 | — | 0.16378 | 0.03001 | 0.03245 | 0.04843 |
| 8 | Mask | F32 | 1024 × 512 | — | 0.15833 | 0.03747 | 0.04204 | 0.05026 |
| 8 | Bias | F32 | 1024 × 512 | — | 0.14942 | 0.03530 | 0.03808 | 0.04631 |
| 8 | Train | F32 | 1024 × 512 | — | 0.18720 | 0.08177 | 0.08425 | 0.16328 |
| 8 | Scale | F32 | 512 × 2048 | — | 0.30593 | 0.06804 | 0.06731 | 0.05265 |
| 8 | Mask | F32 | 512 × 2048 | — | 0.30536 | 0.07202 | 0.07230 | 0.06844 |
| 8 | Bias | F32 | 512 × 2048 | — | 0.28453 | 0.06508 | 0.06343 | 0.05278 |
| 8 | Train | F32 | 512 × 2048 | — | 0.37583 | 0.14546 | 0.14839 | 0.21307 |
| 8 | Scale | F64 | 4096 × 16 | — | 0.05611 | 0.01095 | 0.01062 | 0.03614 |
| 8 | Mask | F64 | 4096 × 16 | — | 0.05463 | 0.01074 | 0.01129 | 0.03477 |
| 8 | Bias | F64 | 4096 × 16 | — | 0.05718 | 0.00989 | 0.00974 | 0.03481 |
| 8 | Train | F64 | 4096 × 16 | — | 0.07686 | 0.02575 | 0.02547 | 0.13780 |
| 8 | Scale | F64 | 1024 × 512 | — | 0.32388 | 0.05937 | 0.06114 | 0.05317 |
| 8 | Mask | F64 | 1024 × 512 | — | 0.31899 | 0.07181 | 0.07248 | 0.06987 |
| 8 | Bias | F64 | 1024 × 512 | — | 0.28781 | 0.06411 | 0.06326 | 0.05279 |
| 8 | Train | F64 | 1024 × 512 | — | 0.38499 | 0.14553 | 0.14625 | 0.21300 |
| 8 | Scale | F64 | 512 × 2048 | — | 0.58862 | 0.11459 | 0.10728 | 0.08613 |
| 8 | Mask | F64 | 512 × 2048 | — | 0.57635 | 0.13592 | 0.13480 | 0.11432 |
| 8 | Bias | F64 | 512 × 2048 | — | 0.50476 | 0.10313 | 0.10340 | 0.08562 |
| 8 | Train | F64 | 512 × 2048 | — | 0.78283 | 0.31993 | 0.31592 | 0.39433 |
| 8 | Dropout | F32 | 4096 × 16 | 10% | 0.12218 | 0.12730 | 0.10860 | 0.26441 |
| 8 | Dropout | F32 | 1024 × 512 | 10% | 0.50719 | 0.51850 | 0.43379 | 1.58624 |
| 8 | Dropout | F32 | 1024 × 512 | 50% | 0.50756 | 0.49467 | 0.44429 | 1.58341 |
| 8 | Dropout | F64 | 4096 × 16 | 10% | 0.16945 | 0.17333 | 0.14788 | 0.26250 |
| 8 | Dropout | F64 | 1024 × 512 | 10% | 0.63694 | 0.65785 | 0.57564 | 1.61729 |
| 8 | Dropout | F64 | 1024 × 512 | 50% | 0.61312 | 0.63428 | 0.56477 | 1.61406 |

Build with Go 1.27.5. Repeat at the baseline with only
`nn/channel_into_bench_test.go` copied in, writing to `/tmp/before`.
An optional third binary includes the intermediate direct-write pilot.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/channel_into_compare.py /tmp/before /tmp/after
```

[Reusable output trials and allocations](../internal/benchcompare/leadership/evidence/m2-channel-into-20270102/timings.csv)

## Channel scaling on Apple M2 Pro, 2027-01-02

CPU FP32 and FP64 binary operations now read contiguous offset views
without copying them. Reads end at the logical extent, fixing a case
where a broadcast vector of 4,096 elements at the start of a larger
allocation could read unrelated data beginning on the second row.
Caller-provided addition outputs retain the existing offset snapshots
to handle overlap. ARM64 vectorizes contiguous multiplication and
reuses aligned channel vectors directly across matrix rows.

Against `60f445cc2`, offset channel multiplication improved
1.99–3.17× and offset mask multiplication improved 1.62–2.85×.
On eight workers, scaling a 512 × 2,048 FP32 offset matrix fell from
0.410 to 0.184 ms and from 8.41 to 4.19 MB allocated per call.
Forward plus backward improved 1.02–1.98× across 36 cases. GoAI
beat PyTorch 2.12.1 CPU in five of 60 forward cases and ten of
36 training cases, with a peak 4.54× lead. PyTorch retained most
wide-tensor wins.

Five short mask or bias comparisons regressed. The largest slowdown
was the eight-worker 1,024 × 512 FP32 bias addition at 0.106 → 0.125 ms.
Longer 128-call trials gave 0.104 → 0.103 ms there. Across all 24
longer controls the median speed ratios ranged from 1.00 to 1.91×.
Small differences are within typical timing noise.

Median milliseconds per call over eight alternating rounds of 16 calls.
Offset reads start one row into storage. Mask multiplies two equally
shaped tensors. Bias adds a channel vector. The offset pilot limits
input reads to the logical view before the ARM64 changes. Training
uses the channel product fixtures below with a nonuniform cotangent
for Scale and Both, and a unit cotangent for Unit.

| Workers | Pass | Mode | Type | Shape | Before | Offset pilot | After | Torch |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | Forward | Scale | F32 | 4096 × 16 | 0.0470 | 0.0473 | 0.0334 | 0.0090 |
| 1 | Forward | Offset | F32 | 4096 × 16 | 0.0575 | 0.0343 | 0.0183 | 0.0088 |
| 1 | Forward | Mask | F32 | 4096 × 16 | 0.0326 | 0.0336 | 0.0207 | 0.0088 |
| 1 | Forward | OffsetMask | F32 | 4096 × 16 | 0.0581 | 0.0329 | 0.0204 | 0.0088 |
| 1 | Forward | Bias | F32 | 4096 × 16 | 0.0197 | 0.0213 | 0.0174 | 0.0091 |
| 1 | Forward | Scale | F32 | 1024 × 512 | 0.2581 | 0.2642 | 0.1373 | 0.0434 |
| 1 | Forward | Offset | F32 | 1024 × 512 | 0.3211 | 0.2260 | 0.1092 | 0.0433 |
| 1 | Forward | Mask | F32 | 1024 × 512 | 0.2160 | 0.2351 | 0.1386 | 0.0629 |
| 1 | Forward | OffsetMask | F32 | 1024 × 512 | 0.3061 | 0.2195 | 0.1214 | 0.0626 |
| 1 | Forward | Bias | F32 | 1024 × 512 | 0.1071 | 0.1167 | 0.1063 | 0.0465 |
| 1 | Forward | Scale | F32 | 512 × 2048 | 0.4174 | 0.4226 | 0.1942 | 0.0871 |
| 1 | Forward | Offset | F32 | 512 × 2048 | 0.5975 | 0.4187 | 0.1882 | 0.0870 |
| 1 | Forward | Mask | F32 | 512 × 2048 | 0.4187 | 0.4200 | 0.2390 | 0.1250 |
| 1 | Forward | OffsetMask | F32 | 512 × 2048 | 0.5728 | 0.4071 | 0.2058 | 0.1249 |
| 1 | Forward | Bias | F32 | 512 × 2048 | 0.1766 | 0.1808 | 0.1588 | 0.0928 |
| 1 | Forward | Scale | F64 | 4096 × 16 | 0.0512 | 0.0534 | 0.0352 | 0.0141 |
| 1 | Forward | Offset | F64 | 4096 × 16 | 0.0999 | 0.0517 | 0.0343 | 0.0141 |
| 1 | Forward | Mask | F64 | 4096 × 16 | 0.0510 | 0.0511 | 0.0438 | 0.0163 |
| 1 | Forward | OffsetMask | F64 | 4096 × 16 | 0.1005 | 0.0519 | 0.0444 | 0.0164 |
| 1 | Forward | Bias | F64 | 4096 × 16 | 0.0427 | 0.0437 | 0.0350 | 0.0147 |
| 1 | Forward | Scale | F64 | 1024 × 512 | 0.2705 | 0.2717 | 0.2007 | 0.0892 |
| 1 | Forward | Offset | F64 | 1024 × 512 | 0.4001 | 0.2386 | 0.1836 | 0.0895 |
| 1 | Forward | Mask | F64 | 1024 × 512 | 0.2465 | 0.2609 | 0.2173 | 0.1238 |
| 1 | Forward | OffsetMask | F64 | 1024 × 512 | 0.3990 | 0.2466 | 0.2045 | 0.1237 |
| 1 | Forward | Bias | F64 | 1024 × 512 | 0.1638 | 0.1712 | 0.1620 | 0.0950 |
| 1 | Forward | Scale | F64 | 512 × 2048 | 0.4667 | 0.5018 | 0.3493 | 0.1712 |
| 1 | Forward | Offset | F64 | 512 × 2048 | 0.8539 | 0.4556 | 0.3045 | 0.1715 |
| 1 | Forward | Mask | F64 | 512 × 2048 | 0.4766 | 0.5142 | 0.4807 | 0.2822 |
| 1 | Forward | OffsetMask | F64 | 512 × 2048 | 0.8804 | 0.4628 | 0.4045 | 0.2854 |
| 1 | Forward | Bias | F64 | 512 × 2048 | 0.3184 | 0.3192 | 0.2928 | 0.1843 |
| 1 | Training | Scale | F32 | 4096 × 16 | 0.0400 | 0.0411 | 0.0254 | 0.0343 |
| 1 | Training | Both | F32 | 4096 × 16 | 0.0792 | 0.0822 | 0.0429 | 0.0435 |
| 1 | Training | Unit | F32 | 4096 × 16 | 0.0771 | 0.0799 | 0.0548 | 0.0369 |
| 1 | Training | Scale | F32 | 1024 × 512 | 0.2884 | 0.2913 | 0.1724 | 0.1500 |
| 1 | Training | Both | F32 | 1024 × 512 | 0.4813 | 0.4898 | 0.2493 | 0.1945 |
| 1 | Training | Unit | F32 | 1024 × 512 | 0.4766 | 0.4806 | 0.3642 | 0.1728 |
| 1 | Training | Scale | F32 | 512 × 2048 | 0.5628 | 0.5687 | 0.3376 | 0.3102 |
| 1 | Training | Both | F32 | 512 × 2048 | 0.9355 | 0.9545 | 0.4729 | 0.4664 |
| 1 | Training | Unit | F32 | 512 × 2048 | 0.9657 | 0.9979 | 0.7333 | 0.3548 |
| 1 | Training | Scale | F64 | 4096 × 16 | 0.0693 | 0.0721 | 0.0506 | 0.0510 |
| 1 | Training | Both | F64 | 4096 × 16 | 0.1266 | 0.1294 | 0.1010 | 0.0661 |
| 1 | Training | Unit | F64 | 4096 × 16 | 0.1215 | 0.1253 | 0.1079 | 0.0584 |
| 1 | Training | Scale | F64 | 1024 × 512 | 0.4411 | 0.4524 | 0.3712 | 0.3061 |
| 1 | Training | Both | F64 | 1024 × 512 | 0.6475 | 0.6536 | 0.5010 | 0.4501 |
| 1 | Training | Unit | F64 | 1024 × 512 | 0.6504 | 0.6469 | 0.5822 | 0.3524 |
| 1 | Training | Scale | F64 | 512 × 2048 | 1.2609 | 1.2865 | 1.1441 | 0.7593 |
| 1 | Training | Both | F64 | 512 × 2048 | 1.6449 | 1.6976 | 1.4206 | 1.1086 |
| 1 | Training | Unit | F64 | 512 × 2048 | 1.6820 | 1.6980 | 1.5262 | 0.8663 |
| 8 | Forward | Scale | F32 | 4096 × 16 | 0.0400 | 0.0406 | 0.0315 | 0.0347 |
| 8 | Forward | Offset | F32 | 4096 × 16 | 0.0569 | 0.0334 | 0.0228 | 0.0325 |
| 8 | Forward | Mask | F32 | 4096 × 16 | 0.0303 | 0.0307 | 0.0232 | 0.0324 |
| 8 | Forward | OffsetMask | F32 | 4096 × 16 | 0.0606 | 0.0300 | 0.0230 | 0.0328 |
| 8 | Forward | Bias | F32 | 4096 × 16 | 0.0239 | 0.0225 | 0.0213 | 0.0332 |
| 8 | Forward | Scale | F32 | 1024 × 512 | 0.1728 | 0.1718 | 0.1335 | 0.0540 |
| 8 | Forward | Offset | F32 | 1024 × 512 | 0.2772 | 0.1553 | 0.1226 | 0.0509 |
| 8 | Forward | Mask | F32 | 1024 × 512 | 0.1469 | 0.1514 | 0.1312 | 0.0535 |
| 8 | Forward | OffsetMask | F32 | 1024 × 512 | 0.2560 | 0.1492 | 0.1210 | 0.0516 |
| 8 | Forward | Bias | F32 | 1024 × 512 | 0.1058 | 0.1177 | 0.1246 | 0.0530 |
| 8 | Forward | Scale | F32 | 512 × 2048 | 0.2442 | 0.2449 | 0.2012 | 0.0569 |
| 8 | Forward | Offset | F32 | 512 × 2048 | 0.4098 | 0.2252 | 0.1844 | 0.0724 |
| 8 | Forward | Mask | F32 | 512 × 2048 | 0.2281 | 0.2424 | 0.2107 | 0.0768 |
| 8 | Forward | OffsetMask | F32 | 512 × 2048 | 0.3996 | 0.2340 | 0.1955 | 0.0775 |
| 8 | Forward | Bias | F32 | 512 × 2048 | 0.1769 | 0.1869 | 0.1867 | 0.0724 |
| 8 | Forward | Scale | F64 | 4096 × 16 | 0.0573 | 0.0610 | 0.0494 | 0.0345 |
| 8 | Forward | Offset | F64 | 4096 × 16 | 0.1111 | 0.0535 | 0.0558 | 0.0365 |
| 8 | Forward | Mask | F64 | 4096 × 16 | 0.0552 | 0.0510 | 0.0555 | 0.0340 |
| 8 | Forward | OffsetMask | F64 | 4096 × 16 | 0.0848 | 0.0554 | 0.0522 | 0.0349 |
| 8 | Forward | Bias | F64 | 4096 × 16 | 0.0570 | 0.0590 | 0.0511 | 0.0358 |
| 8 | Forward | Scale | F64 | 1024 × 512 | 0.2146 | 0.2168 | 0.1873 | 0.0566 |
| 8 | Forward | Offset | F64 | 1024 × 512 | 0.3689 | 0.2025 | 0.1833 | 0.0588 |
| 8 | Forward | Mask | F64 | 1024 × 512 | 0.2034 | 0.2020 | 0.1934 | 0.0597 |
| 8 | Forward | OffsetMask | F64 | 1024 × 512 | 0.3634 | 0.2046 | 0.1907 | 0.0648 |
| 8 | Forward | Bias | F64 | 1024 × 512 | 0.1836 | 0.1773 | 0.1805 | 0.0603 |
| 8 | Forward | Scale | F64 | 512 × 2048 | 0.2821 | 0.2863 | 0.2657 | 0.1037 |
| 8 | Forward | Offset | F64 | 512 × 2048 | 0.6509 | 0.2850 | 0.2625 | 0.1099 |
| 8 | Forward | Mask | F64 | 512 × 2048 | 0.3816 | 0.3802 | 0.3529 | 0.1162 |
| 8 | Forward | OffsetMask | F64 | 512 × 2048 | 0.7845 | 0.3531 | 0.3184 | 0.1225 |
| 8 | Forward | Bias | F64 | 512 × 2048 | 0.2568 | 0.2693 | 0.2628 | 0.1090 |
| 8 | Training | Scale | F32 | 4096 × 16 | 0.0416 | 0.0450 | 0.0295 | 0.1338 |
| 8 | Training | Both | F32 | 4096 × 16 | 0.0773 | 0.0785 | 0.0585 | 0.1651 |
| 8 | Training | Unit | F32 | 4096 × 16 | 0.0829 | 0.0848 | 0.0697 | 0.1649 |
| 8 | Training | Scale | F32 | 1024 × 512 | 0.1888 | 0.1913 | 0.1549 | 0.1715 |
| 8 | Training | Both | F32 | 1024 × 512 | 0.3214 | 0.3192 | 0.2537 | 0.2257 |
| 8 | Training | Unit | F32 | 1024 × 512 | 0.4026 | 0.4123 | 0.3714 | 0.2118 |
| 8 | Training | Scale | F32 | 512 × 2048 | 0.3076 | 0.3095 | 0.2509 | 0.2060 |
| 8 | Training | Both | F32 | 512 × 2048 | 0.4931 | 0.4919 | 0.4000 | 0.2764 |
| 8 | Training | Unit | F32 | 512 × 2048 | 0.6959 | 0.7047 | 0.6583 | 0.2562 |
| 8 | Training | Scale | F64 | 4096 × 16 | 0.0814 | 0.0807 | 0.0689 | 0.1348 |
| 8 | Training | Both | F64 | 4096 × 16 | 0.1209 | 0.1252 | 0.1041 | 0.1686 |
| 8 | Training | Unit | F64 | 4096 × 16 | 0.1250 | 0.1319 | 0.1074 | 0.1651 |
| 8 | Training | Scale | F64 | 1024 × 512 | 0.2815 | 0.2792 | 0.2638 | 0.2056 |
| 8 | Training | Both | F64 | 1024 × 512 | 0.4223 | 0.4276 | 0.3917 | 0.2862 |
| 8 | Training | Unit | F64 | 1024 × 512 | 0.5050 | 0.5046 | 0.4950 | 0.2509 |
| 8 | Training | Scale | F64 | 512 × 2048 | 0.5716 | 0.5659 | 0.5480 | 0.4079 |
| 8 | Training | Both | F64 | 512 × 2048 | 0.8270 | 0.8159 | 0.7997 | 0.5795 |
| 8 | Training | Unit | F64 | 512 × 2048 | 0.9668 | 0.9610 | 0.9433 | 0.4761 |

Build with Go 1.27.5. Repeat at the baseline with only
`nn/channel_forward_bench_test.go` copied in, writing to `/tmp/before`.
The optional third binary is the offset pilot. For the longer control,
set steps to 128, use the benchmark filter
`^BenchmarkChannelForward$/^(Bias|Mask)-` and expect 12 cases.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/channel_forward_compare.py /tmp/before /tmp/after
```

[Channel scaling trials](../internal/benchcompare/leadership/evidence/m2-channel-forward-20270102/timings.csv) · [Long mask and bias controls](../internal/benchcompare/leadership/evidence/m2-channel-forward-20270102/controls.csv)

## Channel product gradients on Apple M2 Pro, 2027-01-02

For contiguous CPU inputs and a broadcast channel vector, ARM64
can accumulate each rounded product directly into its channel sum.
The multiplication and addition remain separate. Half formats narrow
twice per row to match the original multiply and reduction. The path
requires at least 4,096 elements and a channel count divisible by 16.
Half support requires Darwin ARM64 with the corresponding instructions.
Non-default half rounding, half NaN results, routed operations and
backend wrappers retain the original dispatch path.

Compared with `7b3161c44`, forward and backward improved 1.20–1.88×
for the scale alone with an explicit cotangent, 1.14–1.45× for both
inputs and 1.10–1.46× for the scale with a unit cotangent. On eight
workers the 512 × 2,048 FP64 scale-only case fell from 16.83 to
8.44 MB allocated per call and from 0.776 to 0.511 ms. PyTorch 2.12.1
CPU took 0.346 ms there. GoAI won 19 of 72 comparisons, with a peak
4.16× lead on the eight-worker 4,096 × 16 BF16 scale-only case.

Median milliseconds per forward and backward over eight alternating
rounds of 16 calls. All cases multiply an activation matrix by a vector
of channel weights. Scale and Both use the same nonuniform upstream
gradient. Unit includes allocating the unit gradient. Tile is a portable
pilot using local product buffers for half inputs. Its narrow half
cases regressed, so unsupported targets keep the earlier implementation.
GoAI preserves row order and storage precision. PyTorch can accumulate
in another order or precision.

| Workers | Mode | Type | Shape | Before | Tile | After | Torch |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Scale | F16 | 4096 × 16 | 0.0563 | 0.2362 | 0.0348 | 0.0279 |
| 1 | Both | F16 | 4096 × 16 | 0.0613 | 0.2517 | 0.0536 | 0.0346 |
| 1 | Unit | F16 | 4096 × 16 | 0.0731 | 0.2557 | 0.0595 | 0.0297 |
| 1 | Scale | F16 | 1024 × 512 | 0.3103 | 0.7845 | 0.2477 | 0.0992 |
| 1 | Both | F16 | 1024 × 512 | 0.3882 | 0.8738 | 0.3267 | 0.1215 |
| 1 | Unit | F16 | 1024 × 512 | 0.4895 | 0.9708 | 0.4365 | 0.1146 |
| 1 | Scale | F16 | 512 × 2048 | 0.5362 | 1.5492 | 0.4322 | 0.1893 |
| 1 | Both | F16 | 512 × 2048 | 0.6864 | 1.6792 | 0.5719 | 0.2368 |
| 1 | Unit | F16 | 512 × 2048 | 0.8813 | 1.8978 | 0.7754 | 0.2270 |
| 1 | Scale | BF16 | 4096 × 16 | 0.0421 | 0.2030 | 0.0245 | 0.0408 |
| 1 | Both | BF16 | 4096 × 16 | 0.0571 | 0.2240 | 0.0448 | 0.0561 |
| 1 | Unit | BF16 | 4096 × 16 | 0.0686 | 0.2490 | 0.0561 | 0.0439 |
| 1 | Scale | BF16 | 1024 × 512 | 0.2931 | 0.7505 | 0.2182 | 0.2208 |
| 1 | Both | BF16 | 1024 × 512 | 0.3779 | 0.8344 | 0.3026 | 0.3140 |
| 1 | Unit | BF16 | 1024 × 512 | 0.4864 | 0.9324 | 0.4072 | 0.2396 |
| 1 | Scale | BF16 | 512 × 2048 | 0.5132 | 1.4536 | 0.3946 | 0.4407 |
| 1 | Both | BF16 | 512 × 2048 | 0.6600 | 1.5998 | 0.5375 | 0.6215 |
| 1 | Unit | BF16 | 512 × 2048 | 0.8589 | 1.8159 | 0.7560 | 0.4754 |
| 1 | Scale | F32 | 4096 × 16 | 0.0783 | 0.0645 | 0.0417 | 0.0331 |
| 1 | Both | F32 | 4096 × 16 | 0.1133 | 0.1009 | 0.0795 | 0.0433 |
| 1 | Unit | F32 | 4096 × 16 | 0.1130 | 0.0985 | 0.0774 | 0.0369 |
| 1 | Scale | F32 | 1024 × 512 | 0.4646 | 0.4230 | 0.2930 | 0.1513 |
| 1 | Both | F32 | 1024 × 512 | 0.6646 | 0.6256 | 0.4884 | 0.1958 |
| 1 | Unit | F32 | 1024 × 512 | 0.6544 | 0.6121 | 0.4924 | 0.1741 |
| 1 | Scale | F32 | 512 × 2048 | 0.9517 | 0.8143 | 0.5999 | 0.3184 |
| 1 | Both | F32 | 512 × 2048 | 1.3234 | 1.2077 | 0.9652 | 0.4807 |
| 1 | Unit | F32 | 512 × 2048 | 1.2644 | 1.1555 | 0.9753 | 0.3656 |
| 1 | Scale | F64 | 4096 × 16 | 0.1240 | 0.0852 | 0.0727 | 0.0512 |
| 1 | Both | F64 | 4096 × 16 | 0.1762 | 0.1496 | 0.1291 | 0.0676 |
| 1 | Unit | F64 | 4096 × 16 | 0.1673 | 0.1423 | 0.1258 | 0.0592 |
| 1 | Scale | F64 | 1024 × 512 | 0.6219 | 0.4806 | 0.4442 | 0.3176 |
| 1 | Both | F64 | 1024 × 512 | 0.8182 | 0.6980 | 0.6490 | 0.4724 |
| 1 | Unit | F64 | 1024 × 512 | 0.7999 | 0.6622 | 0.6516 | 0.3697 |
| 1 | Scale | F64 | 512 × 2048 | 1.5906 | 0.9514 | 1.3215 | 0.7518 |
| 1 | Both | F64 | 512 × 2048 | 2.0739 | 1.3531 | 1.6939 | 1.1068 |
| 1 | Unit | F64 | 512 × 2048 | 1.8989 | 1.2702 | 1.7023 | 0.8992 |
| 8 | Scale | F16 | 4096 × 16 | 0.0589 | 0.2434 | 0.0357 | 0.1260 |
| 8 | Both | F16 | 4096 × 16 | 0.0637 | 0.2706 | 0.0520 | 0.1535 |
| 8 | Unit | F16 | 4096 × 16 | 0.0778 | 0.2650 | 0.0706 | 0.1496 |
| 8 | Scale | F16 | 1024 × 512 | 0.2343 | 0.2996 | 0.1598 | 0.1442 |
| 8 | Both | F16 | 1024 × 512 | 0.3144 | 0.3775 | 0.2383 | 0.1828 |
| 8 | Unit | F16 | 1024 × 512 | 0.4446 | 0.4902 | 0.3718 | 0.1812 |
| 8 | Scale | F16 | 512 × 2048 | 0.3398 | 0.4318 | 0.2225 | 0.1777 |
| 8 | Both | F16 | 512 × 2048 | 0.4503 | 0.5149 | 0.3501 | 0.2369 |
| 8 | Unit | F16 | 512 × 2048 | 0.7053 | 0.8103 | 0.6254 | 0.2228 |
| 8 | Scale | BF16 | 4096 × 16 | 0.0469 | 0.2165 | 0.0295 | 0.1227 |
| 8 | Both | BF16 | 4096 × 16 | 0.0673 | 0.2466 | 0.0483 | 0.1580 |
| 8 | Unit | BF16 | 4096 × 16 | 0.0797 | 0.2425 | 0.0658 | 0.1574 |
| 8 | Scale | BF16 | 1024 × 512 | 0.2370 | 0.2977 | 0.1597 | 0.1681 |
| 8 | Both | BF16 | 1024 × 512 | 0.3053 | 0.3710 | 0.2357 | 0.2218 |
| 8 | Unit | BF16 | 1024 × 512 | 0.4260 | 0.4860 | 0.3635 | 0.2054 |
| 8 | Scale | BF16 | 512 × 2048 | 0.3265 | 0.4194 | 0.2170 | 0.2025 |
| 8 | Both | BF16 | 512 × 2048 | 0.4425 | 0.5153 | 0.3334 | 0.2714 |
| 8 | Unit | BF16 | 512 × 2048 | 0.7042 | 0.8034 | 0.6011 | 0.2443 |
| 8 | Scale | F32 | 4096 × 16 | 0.0785 | 0.0920 | 0.0497 | 0.1155 |
| 8 | Both | F32 | 4096 × 16 | 0.1237 | 0.1222 | 0.0853 | 0.1507 |
| 8 | Unit | F32 | 4096 × 16 | 0.1239 | 0.1163 | 0.0926 | 0.1473 |
| 8 | Scale | F32 | 1024 × 512 | 0.3338 | 0.2474 | 0.1957 | 0.1678 |
| 8 | Both | F32 | 1024 × 512 | 0.4665 | 0.3856 | 0.3304 | 0.2179 |
| 8 | Unit | F32 | 1024 × 512 | 0.5492 | 0.4528 | 0.4279 | 0.2138 |
| 8 | Scale | F32 | 512 × 2048 | 0.4968 | 0.3698 | 0.3034 | 0.1963 |
| 8 | Both | F32 | 512 × 2048 | 0.6791 | 0.5517 | 0.4830 | 0.2709 |
| 8 | Unit | F32 | 512 × 2048 | 0.8681 | 0.7836 | 0.6783 | 0.2610 |
| 8 | Scale | F64 | 4096 × 16 | 0.1354 | 0.1092 | 0.0817 | 0.1298 |
| 8 | Both | F64 | 4096 × 16 | 0.1805 | 0.1638 | 0.1332 | 0.1683 |
| 8 | Unit | F64 | 4096 × 16 | 0.1871 | 0.1551 | 0.1323 | 0.1588 |
| 8 | Scale | F64 | 1024 × 512 | 0.4478 | 0.3049 | 0.2836 | 0.1934 |
| 8 | Both | F64 | 1024 × 512 | 0.5966 | 0.4640 | 0.4392 | 0.2631 |
| 8 | Unit | F64 | 1024 × 512 | 0.6507 | 0.5281 | 0.4993 | 0.2482 |
| 8 | Scale | F64 | 512 × 2048 | 0.7764 | 0.5130 | 0.5110 | 0.3461 |
| 8 | Both | F64 | 512 × 2048 | 1.0011 | 0.7232 | 0.7321 | 0.5087 |
| 8 | Unit | F64 | 512 × 2048 | 1.1659 | 0.9444 | 0.8903 | 0.3940 |

Build with Go 1.27.5. Repeat at the baseline with only
`nn/product_reduce_bench_test.go` copied in, writing to `/tmp/before`.
An optional third argument takes the intermediate tile pilot.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/product_reduce_compare.py /tmp/before /tmp/after
```

[Channel product trials and allocations](../internal/benchcompare/leadership/evidence/m2-product-reduce-20270102/timings.csv)

## Channel gradients on Apple M2 Pro, 2027-01-02

BackwardOnce and BackwardOnceGrad skip multiplication gradients that
cannot reach a requested tensor. Hooks and anomaly detection retain
the full backward pass. Channel gradients sum in the original row order
with rounding after every addition, including FP16 and BF16. ARM64
vectorizes independent columns. Darwin ARM64 uses native half conversion
when supported and replays NaN results through the portable loop.
DropPath copies its first kept mask row to subsequent survivors.

Compared with `539219e3c`, channel scaling improved 1.01–18.87×,
dropout 1.03–1.27× and residual training 1.09–1.64×. The smallest
difference is within typical timing noise. On eight workers the
1,024 × 512 frozen BF16 scale case fell from 6.064 to 0.397 ms and
from 4.214 to 3.164 MB allocated per call. PyTorch 2.12.1 CPU took
0.158 ms on that case. GoAI won nine of 48 channel comparisons,
12 of 16 dropout comparisons and two of 16 residual comparisons.
The remaining gap is largest on wide tensors.

Median milliseconds per forward and backward over eight alternating
rounds of eight calls. Each call creates a tape and seeds the backward
pass with ones. Frozen requests only the activation gradient of x
times a channel vector. Scale requests only the vector gradient.
The Both case requests both gradients. Dropout and Residual request only x,
using 10% dropout or x + DropPath(x). PyTorch uses a broadcast row
mask for stochastic depth. GoAI keeps a dense mask. The tile pilot
skips frozen products and uses the portable half reduction, before
the vector kernels and mask row copies.

| Workers | Mode | Type | Shape | Before | Tile | After | Torch |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Frozen | F16 | 4096 × 16 | 0.8623 | 0.0640 | 0.0657 | 0.0278 |
| 1 | Scale | F16 | 4096 × 16 | 0.8291 | 0.1568 | 0.0559 | 0.0295 |
| 1 | Both | F16 | 4096 × 16 | 0.8283 | 0.1863 | 0.0874 | 0.0370 |
| 1 | Dropout | F16 | 4096 × 16 | 0.1940 | 0.1884 | 0.1883 | 0.2138 |
| 1 | Residual | F16 | 4096 × 16 | 0.1630 | 0.1586 | 0.1200 | 0.0608 |
| 1 | Frozen | F16 | 1024 × 512 | 6.6062 | 0.4409 | 0.4417 | 0.0747 |
| 1 | Scale | F16 | 1024 × 512 | 6.5388 | 0.7064 | 0.4935 | 0.1159 |
| 1 | Both | F16 | 1024 × 512 | 6.5349 | 0.8058 | 0.5894 | 0.1412 |
| 1 | Dropout | F16 | 1024 × 512 | 1.4722 | 1.4121 | 1.4164 | 1.5779 |
| 1 | Residual | F16 | 1024 × 512 | 0.8684 | 0.7875 | 0.6052 | 0.1458 |
| 1 | Frozen | BF16 | 4096 × 16 | 0.7597 | 0.0395 | 0.0403 | 0.0414 |
| 1 | Scale | BF16 | 4096 × 16 | 0.7611 | 0.1275 | 0.0519 | 0.0439 |
| 1 | Both | BF16 | 4096 × 16 | 0.7591 | 0.1537 | 0.0791 | 0.0587 |
| 1 | Dropout | BF16 | 4096 × 16 | 0.1889 | 0.1817 | 0.1823 | 0.2348 |
| 1 | Residual | BF16 | 4096 × 16 | 0.1490 | 0.1426 | 0.1159 | 0.1064 |
| 1 | Frozen | BF16 | 1024 × 512 | 6.0728 | 0.4100 | 0.4120 | 0.2060 |
| 1 | Scale | BF16 | 1024 × 512 | 6.0336 | 0.6840 | 0.4753 | 0.2386 |
| 1 | Both | BF16 | 1024 × 512 | 6.0254 | 0.7743 | 0.5707 | 0.3286 |
| 1 | Dropout | BF16 | 1024 × 512 | 1.4729 | 1.4033 | 1.4136 | 1.7391 |
| 1 | Residual | BF16 | 1024 × 512 | 0.8527 | 0.7493 | 0.5969 | 0.5691 |
| 1 | Frozen | F32 | 4096 × 16 | 0.1736 | 0.0978 | 0.0995 | 0.0322 |
| 1 | Scale | F32 | 4096 × 16 | 0.1756 | 0.1396 | 0.1088 | 0.0364 |
| 1 | Both | F32 | 4096 × 16 | 0.1754 | 0.1760 | 0.1486 | 0.0462 |
| 1 | Dropout | F32 | 4096 × 16 | 0.3069 | 0.2734 | 0.2773 | 0.2215 |
| 1 | Residual | F32 | 4096 × 16 | 0.2509 | 0.2169 | 0.1930 | 0.0713 |
| 1 | Frozen | F32 | 1024 × 512 | 1.0678 | 0.6927 | 0.7170 | 0.1209 |
| 1 | Scale | F32 | 1024 × 512 | 1.0106 | 0.8099 | 0.7194 | 0.1761 |
| 1 | Both | F32 | 1024 × 512 | 1.0050 | 1.0171 | 0.9069 | 0.2189 |
| 1 | Dropout | F32 | 1024 × 512 | 2.2162 | 1.9467 | 1.9756 | 1.6548 |
| 1 | Residual | F32 | 1024 × 512 | 1.2303 | 1.1399 | 1.0168 | 0.2540 |
| 1 | Frozen | F64 | 4096 × 16 | 0.2494 | 0.1537 | 0.1619 | 0.0467 |
| 1 | Scale | F64 | 4096 × 16 | 0.2485 | 0.1886 | 0.1650 | 0.0582 |
| 1 | Both | F64 | 4096 × 16 | 0.2462 | 0.2444 | 0.2303 | 0.0739 |
| 1 | Dropout | F64 | 4096 × 16 | 0.3999 | 0.3599 | 0.3642 | 0.2468 |
| 1 | Residual | F64 | 4096 × 16 | 0.3282 | 0.2942 | 0.2758 | 0.0950 |
| 1 | Frozen | F64 | 1024 × 512 | 1.1955 | 0.8158 | 0.8562 | 0.2467 |
| 1 | Scale | F64 | 1024 × 512 | 1.0804 | 0.8893 | 0.9080 | 0.3581 |
| 1 | Both | F64 | 1024 × 512 | 1.0806 | 1.1138 | 1.0732 | 0.5093 |
| 1 | Dropout | F64 | 1024 × 512 | 2.5340 | 2.1333 | 2.1352 | 1.8727 |
| 1 | Residual | F64 | 1024 × 512 | 1.5260 | 1.5237 | 1.4062 | 0.5002 |
| 8 | Frozen | F16 | 4096 × 16 | 0.8985 | 0.0720 | 0.0722 | 0.1216 |
| 8 | Scale | F16 | 4096 × 16 | 0.8674 | 0.1744 | 0.0574 | 0.1571 |
| 8 | Both | F16 | 4096 × 16 | 0.8651 | 0.2060 | 0.0930 | 0.1812 |
| 8 | Dropout | F16 | 4096 × 16 | 0.1753 | 0.1561 | 0.1561 | 0.3402 |
| 8 | Residual | F16 | 4096 × 16 | 0.1858 | 0.1706 | 0.1131 | 0.2100 |
| 8 | Frozen | F16 | 1024 × 512 | 6.5578 | 0.3962 | 0.4038 | 0.1436 |
| 8 | Scale | F16 | 1024 × 512 | 6.5530 | 0.7331 | 0.4541 | 0.1842 |
| 8 | Both | F16 | 1024 × 512 | 6.5367 | 0.8057 | 0.5303 | 0.2243 |
| 8 | Dropout | F16 | 1024 × 512 | 0.7333 | 0.6527 | 0.6709 | 1.6479 |
| 8 | Residual | F16 | 1024 × 512 | 0.8517 | 0.7699 | 0.6001 | 0.2352 |
| 8 | Frozen | BF16 | 4096 × 16 | 0.8017 | 0.0652 | 0.0661 | 0.1209 |
| 8 | Scale | BF16 | 4096 × 16 | 0.7899 | 0.1683 | 0.0787 | 0.1541 |
| 8 | Both | BF16 | 4096 × 16 | 0.7929 | 0.1759 | 0.0894 | 0.1890 |
| 8 | Dropout | BF16 | 4096 × 16 | 0.1861 | 0.1509 | 0.1467 | 0.3545 |
| 8 | Residual | BF16 | 4096 × 16 | 0.1839 | 0.1746 | 0.1288 | 0.2256 |
| 8 | Frozen | BF16 | 1024 × 512 | 6.0637 | 0.3733 | 0.3975 | 0.1582 |
| 8 | Scale | BF16 | 1024 × 512 | 6.0420 | 0.7077 | 0.4459 | 0.1999 |
| 8 | Both | BF16 | 1024 × 512 | 6.0563 | 0.7563 | 0.5375 | 0.2491 |
| 8 | Dropout | BF16 | 1024 × 512 | 0.7166 | 0.6589 | 0.6603 | 1.7160 |
| 8 | Residual | BF16 | 1024 × 512 | 0.8421 | 0.7242 | 0.6015 | 0.2913 |
| 8 | Frozen | F32 | 4096 × 16 | 0.2032 | 0.1149 | 0.1213 | 0.1146 |
| 8 | Scale | F32 | 4096 × 16 | 0.1912 | 0.1516 | 0.1103 | 0.1520 |
| 8 | Both | F32 | 4096 × 16 | 0.1838 | 0.1937 | 0.1462 | 0.1813 |
| 8 | Dropout | F32 | 4096 × 16 | 0.2581 | 0.2205 | 0.2256 | 0.3422 |
| 8 | Residual | F32 | 4096 × 16 | 0.3040 | 0.2382 | 0.2360 | 0.2092 |
| 8 | Frozen | F32 | 1024 × 512 | 0.9122 | 0.5473 | 0.5606 | 0.1538 |
| 8 | Scale | F32 | 1024 × 512 | 0.8355 | 0.6904 | 0.5467 | 0.1997 |
| 8 | Both | F32 | 1024 × 512 | 0.8042 | 0.8311 | 0.7216 | 0.2564 |
| 8 | Dropout | F32 | 1024 × 512 | 1.0000 | 0.8983 | 0.8960 | 1.6777 |
| 8 | Residual | F32 | 1024 × 512 | 1.1129 | 1.0296 | 0.8774 | 0.2613 |
| 8 | Frozen | F64 | 4096 × 16 | 0.2933 | 0.1992 | 0.1927 | 0.1207 |
| 8 | Scale | F64 | 4096 × 16 | 0.2764 | 0.2190 | 0.1882 | 0.1586 |
| 8 | Both | F64 | 4096 × 16 | 0.2793 | 0.2683 | 0.2530 | 0.1968 |
| 8 | Dropout | F64 | 4096 × 16 | 0.3609 | 0.3063 | 0.3052 | 0.3520 |
| 8 | Residual | F64 | 4096 × 16 | 0.3901 | 0.3325 | 0.3265 | 0.2158 |
| 8 | Frozen | F64 | 1024 × 512 | 1.0548 | 0.6834 | 0.7363 | 0.1733 |
| 8 | Scale | F64 | 1024 × 512 | 0.9977 | 0.8183 | 0.6732 | 0.2333 |
| 8 | Both | F64 | 1024 × 512 | 0.9971 | 1.0356 | 0.9480 | 0.3232 |
| 8 | Dropout | F64 | 1024 × 512 | 1.2211 | 1.1077 | 1.1229 | 1.7153 |
| 8 | Residual | F64 | 1024 × 512 | 1.5807 | 1.3139 | 1.2903 | 0.2947 |

Build with Go 1.27.5. Repeat at the baseline with only
`nn/masked_vjp_bench_test.go` copied in, writing to `/tmp/before`.
To include the optional pilot, restore the baseline DropPath, disable
the native broadcast reductions and pass that binary as a third argument.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/masked_vjp_compare.py /tmp/before /tmp/after
```

[Channel training trials and allocations](../internal/benchcompare/leadership/evidence/m2-masked-vjp-20270102/timings.csv)

## Half-precision training on Apple M2 Pro, 2027-01-02

CPU and reference backends now support FP16 and BF16 multiplication
and addition. This enables dropout, stochastic depth and accumulation
of the gradients from two residual branches. Revision `66046e7c7`
returned a missing-kernel error for these half operations. The timing
baseline below is the newly registered scalar reference.

The CPU implementation processes bounded tiles with a portable Go
fallback. On Darwin ARM64 the vector path widens, computes and narrows
in registers when supported. Non-default floating-point control settings
and NaN outputs use the fallback. The fallback widens both operands to
FP64 before arithmetic to match signaling NaN handling. Tests compare
raw storage against the reference across all 65,536 encodings of one
operand paired with a permutation of the other, plus random finite
inputs, offsets, transposes, broadcasting and partial tiles.

GoAI won all eight dropout forward comparisons against PyTorch 2.12.1
CPU by up to 4.11×. It won seven of eight forward-plus-backward cases
by up to 2.32×. PyTorch won six of eight residual cases and 13 of 24
standalone arithmetic comparisons. On eight workers, BF16 dropout
forward and backward over 524,288 activations took 0.762 ms in GoAI
and 1.767 ms in PyTorch.

Median milliseconds per call over eight alternating rounds of four
calls. Bias adds a vector along the final axis. Dropout uses 10% drop.
Backward includes dropout forward with a unit cotangent. Residual
includes forward and backward for x + DropPath(x) at 10% drop with
the same x in both branches. PyTorch broadcasts one mask value per
row. GoAI fills a dense mask by row. Random sequences differ across
libraries. The tile pilot uses FP32 scratch arithmetic and the original
scalar DropPath mask fill. Its NaN behavior differed from the oracle
and was corrected in the final implementation.

| Workers | Operation | Type | Shape | Reference | Tile | CPU | PyTorch |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Mul | F16 | 4096 × 16 | 1.4949 | 0.0563 | 0.0225 | 0.0056 |
| 1 | Add | F16 | 4096 × 16 | 1.4890 | 0.0264 | 0.0106 | 0.0057 |
| 1 | Bias | F16 | 4096 × 16 | 1.9244 | 0.0399 | 0.0131 | 0.0067 |
| 1 | Dropout | F16 | 4096 × 16 | 1.8936 | 0.1844 | 0.1535 | 0.2042 |
| 1 | Backward | F16 | 4096 × 16 | 5.2107 | 0.3133 | 0.2176 | 0.2283 |
| 1 | Residual | F16 | 4096 × 16 | 8.5507 | 0.7675 | 0.2113 | 0.0654 |
| 1 | Mul | F16 | 1024 × 512 | 12.3590 | 0.3584 | 0.1283 | 0.0340 |
| 1 | Add | F16 | 1024 × 512 | 12.1537 | 0.2252 | 0.1229 | 0.0340 |
| 1 | Bias | F16 | 1024 × 512 | 15.3391 | 0.4325 | 0.1141 | 0.0256 |
| 1 | Dropout | F16 | 1024 × 512 | 14.4135 | 1.5512 | 1.2981 | 1.5938 |
| 1 | Backward | F16 | 1024 × 512 | 39.4148 | 2.4433 | 1.7616 | 1.6714 |
| 1 | Residual | F16 | 1024 × 512 | 63.7727 | 5.3955 | 1.0682 | 0.1593 |
| 1 | Mul | BF16 | 4096 × 16 | 1.4464 | 0.0356 | 0.0094 | 0.0130 |
| 1 | Add | BF16 | 4096 × 16 | 1.4467 | 0.0209 | 0.0099 | 0.0256 |
| 1 | Bias | BF16 | 4096 × 16 | 1.8281 | 0.0277 | 0.0116 | 0.0266 |
| 1 | Dropout | BF16 | 4096 × 16 | 1.5501 | 0.1736 | 0.1462 | 0.2180 |
| 1 | Backward | BF16 | 4096 × 16 | 4.5952 | 0.2720 | 0.1995 | 0.2461 |
| 1 | Residual | BF16 | 4096 × 16 | 8.0270 | 0.6373 | 0.1829 | 0.1138 |
| 1 | Mul | BF16 | 1024 × 512 | 12.1272 | 0.3385 | 0.1408 | 0.0931 |
| 1 | Add | BF16 | 1024 × 512 | 12.0084 | 0.1886 | 0.1110 | 0.1937 |
| 1 | Bias | BF16 | 1024 × 512 | 15.0248 | 0.4025 | 0.1163 | 0.1936 |
| 1 | Dropout | BF16 | 1024 × 512 | 13.3880 | 1.5315 | 1.2650 | 1.7025 |
| 1 | Backward | BF16 | 1024 × 512 | 37.6683 | 2.3694 | 1.7376 | 1.8363 |
| 1 | Residual | BF16 | 1024 × 512 | 63.0726 | 4.7828 | 1.0622 | 0.6006 |
| 8 | Mul | F16 | 4096 × 16 | 1.3989 | 0.0402 | 0.0214 | 0.0332 |
| 8 | Add | F16 | 4096 × 16 | 1.2813 | 0.0202 | 0.0142 | 0.0317 |
| 8 | Bias | F16 | 4096 × 16 | 1.6482 | 0.0337 | 0.0170 | 0.0345 |
| 8 | Dropout | F16 | 4096 × 16 | 1.5155 | 0.1178 | 0.1012 | 0.2611 |
| 8 | Backward | F16 | 4096 × 16 | 4.3602 | 0.2195 | 0.1706 | 0.3570 |
| 8 | Residual | F16 | 4096 × 16 | 7.0183 | 0.6952 | 0.2101 | 0.2109 |
| 8 | Mul | F16 | 1024 × 512 | 10.3592 | 0.1731 | 0.1012 | 0.0426 |
| 8 | Add | F16 | 1024 × 512 | 10.2379 | 0.1220 | 0.0792 | 0.0428 |
| 8 | Bias | F16 | 1024 × 512 | 13.1929 | 0.2330 | 0.1024 | 0.0425 |
| 8 | Dropout | F16 | 1024 × 512 | 11.6796 | 0.5257 | 0.4327 | 1.5819 |
| 8 | Backward | F16 | 1024 × 512 | 33.2696 | 1.0166 | 0.8065 | 1.7293 |
| 8 | Residual | F16 | 1024 × 512 | 54.6631 | 4.4819 | 0.9495 | 0.2535 |
| 8 | Mul | BF16 | 4096 × 16 | 1.2268 | 0.0304 | 0.0137 | 0.0358 |
| 8 | Add | BF16 | 4096 × 16 | 1.2242 | 0.0166 | 0.0116 | 0.0399 |
| 8 | Bias | BF16 | 4096 × 16 | 1.5757 | 0.0251 | 0.0141 | 0.0388 |
| 8 | Dropout | BF16 | 4096 × 16 | 1.3891 | 0.1025 | 0.0811 | 0.2799 |
| 8 | Backward | BF16 | 4096 × 16 | 3.9657 | 0.2127 | 0.1904 | 0.3792 |
| 8 | Residual | BF16 | 4096 × 16 | 6.5901 | 0.5887 | 0.1896 | 0.2331 |
| 8 | Mul | BF16 | 1024 × 512 | 9.8623 | 0.1495 | 0.0930 | 0.0521 |
| 8 | Add | BF16 | 1024 × 512 | 9.7559 | 0.1139 | 0.0841 | 0.0677 |
| 8 | Bias | BF16 | 1024 × 512 | 12.7444 | 0.2240 | 0.0928 | 0.0719 |
| 8 | Dropout | BF16 | 1024 × 512 | 10.4369 | 0.4794 | 0.4010 | 1.6499 |
| 8 | Backward | BF16 | 1024 × 512 | 30.2172 | 1.0312 | 0.7623 | 1.7665 |
| 8 | Residual | BF16 | 1024 × 512 | 52.1469 | 3.9547 | 0.9159 | 0.3329 |

Build with Go 1.27.5. For `/tmp/ref`, repeat at the baseline with
only the new registrations in `backend/ref/elementwise.go` and
`nn/half_training_bench_test.go` copied in. The optional third
argument accepts the intermediate tile pilot.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/half_training_compare.py /tmp/ref /tmp/after
```

[Half training trials and allocations](../internal/benchcompare/leadership/evidence/m2-half-training-20270102/timings.csv)

## Training masks on Apple M2 Pro, 2027-01-02

Dropout and DARE now compare each draw's low 53 bits to an integer
cutoff. Large tensors split across workers at the corresponding offsets
in Go's PCG sequence. Each full tile interleaves four quarters of that
same sequence. The last range advances the caller's generator for the
next tensor. Offset calculations depend on Go 1.27's PCG transition
and serialized state. Unrecognized state encodings use serial draws.

Tests compare all four mask storage formats to sequential rand/v2
draws, including state after successive calls and threshold boundaries.
DARE tests cover dropped nonfinite deltas and transposed views.
Dropout retains the recorded multiply for autograd. CPU multiply
currently supports FP32 and FP64 for this path, so half-precision
dropout has mask tests only.

Against `b151dd5fe`, forward dropout improved 1.91–12.17×, forward
plus backward 1.58–7.47× and DARE 2.26–24.41×. GoAI beat the faster
tested PyTorch 2.12.1 CPU variant in 38 of 48 cases, including all 24
eight-worker cases. PyTorch won all six single-worker backward cases,
three single-worker FP16 DARE cases and the small single-worker FP64
forward case. Parallel execution adds small per-worker allocations.

Median milliseconds per call over eight alternating rounds of 12
calls. Backward includes forward, a unit output cotangent and the
input gradient. DARE applies dropout to the weight difference and
adds the base. The serial pilot uses the integer threshold and tiled
conversion before parallelism and four-way interleaving. PyTorch uses
either explicit FP64 random draws or native functional dropout.
Native DARE works in parameter precision. PyTorch's generator produces
different masks, so exact parity uses the Go scalar reference.

| Workers | Operation | Type | Shape | Drop | Before | Serial | After | Torch explicit | Native |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | DARE | F16 | 4096 × 16 | 90% | 0.762 | 0.346 | 0.213 | 0.311 | 0.204 |
| 1 | DARE | F16 | 1024 × 512 | 90% | 6.203 | 2.690 | 1.610 | 2.459 | 1.581 |
| 1 | DARE | F16 | 1024 × 512 | 50% | 10.109 | 2.674 | 1.596 | 2.468 | 1.580 |
| 1 | DARE | BF16 | 4096 × 16 | 90% | 0.703 | 0.329 | 0.194 | 0.336 | 0.255 |
| 1 | DARE | BF16 | 1024 × 512 | 90% | 5.685 | 2.669 | 1.585 | 2.631 | 1.952 |
| 1 | DARE | BF16 | 1024 × 512 | 50% | 9.571 | 2.662 | 1.585 | 2.630 | 1.941 |
| 1 | DARE | F32 | 4096 × 16 | 90% | 0.416 | 0.319 | 0.182 | 0.314 | 0.209 |
| 1 | Dropout | F32 | 4096 × 16 | 10% | 0.427 | 0.387 | 0.192 | 0.230 | 0.196 |
| 1 | Backward | F32 | 4096 × 16 | 10% | 0.538 | 0.499 | 0.306 | 0.257 | 0.224 |
| 1 | DARE | F32 | 1024 × 512 | 90% | 3.436 | 2.619 | 1.522 | 2.468 | 1.686 |
| 1 | Dropout | F32 | 1024 × 512 | 10% | 3.357 | 3.051 | 1.495 | 1.807 | 1.558 |
| 1 | Backward | F32 | 1024 × 512 | 10% | 3.995 | 3.666 | 2.107 | 1.912 | 1.657 |
| 1 | DARE | F32 | 1024 × 512 | 50% | 7.026 | 2.582 | 1.495 | 2.466 | 1.684 |
| 1 | Dropout | F32 | 1024 × 512 | 50% | 6.592 | 4.628 | 1.489 | 1.807 | 1.559 |
| 1 | Backward | F32 | 1024 × 512 | 50% | 7.179 | 5.240 | 2.084 | 1.906 | 1.657 |
| 1 | DARE | F64 | 4096 × 16 | 90% | 0.428 | 0.323 | 0.185 | 0.289 | 0.245 |
| 1 | Dropout | F64 | 4096 × 16 | 10% | 0.461 | 0.424 | 0.241 | 0.246 | 0.211 |
| 1 | Backward | F64 | 4096 × 16 | 10% | 0.605 | 0.570 | 0.384 | 0.283 | 0.247 |
| 1 | DARE | F64 | 1024 × 512 | 90% | 3.406 | 2.576 | 1.388 | 2.257 | 1.938 |
| 1 | Dropout | F64 | 1024 × 512 | 10% | 3.486 | 3.212 | 1.666 | 1.936 | 1.676 |
| 1 | Backward | F64 | 1024 × 512 | 10% | 4.117 | 3.829 | 2.309 | 2.140 | 1.876 |
| 1 | DARE | F64 | 1024 × 512 | 50% | 6.958 | 2.454 | 1.335 | 2.260 | 1.934 |
| 1 | Dropout | F64 | 1024 × 512 | 50% | 6.626 | 4.687 | 1.624 | 1.934 | 1.677 |
| 1 | Backward | F64 | 1024 × 512 | 50% | 7.324 | 5.381 | 2.291 | 2.139 | 1.874 |
| 8 | DARE | F16 | 4096 × 16 | 90% | 0.766 | 0.358 | 0.091 | 0.508 | 0.322 |
| 8 | DARE | F16 | 1024 × 512 | 90% | 6.153 | 2.690 | 0.395 | 2.070 | 1.626 |
| 8 | DARE | F16 | 1024 × 512 | 50% | 10.034 | 2.674 | 0.411 | 2.062 | 1.631 |
| 8 | DARE | BF16 | 4096 × 16 | 90% | 0.699 | 0.332 | 0.081 | 0.503 | 0.350 |
| 8 | DARE | BF16 | 1024 × 512 | 90% | 5.637 | 2.672 | 0.404 | 2.086 | 1.735 |
| 8 | DARE | BF16 | 1024 × 512 | 50% | 9.497 | 2.665 | 0.402 | 2.074 | 1.733 |
| 8 | DARE | F32 | 4096 × 16 | 90% | 0.420 | 0.319 | 0.097 | 0.487 | 0.329 |
| 8 | Dropout | F32 | 4096 × 16 | 10% | 0.454 | 0.412 | 0.138 | 0.335 | 0.254 |
| 8 | Backward | F32 | 4096 × 16 | 10% | 0.594 | 0.532 | 0.260 | 0.432 | 0.354 |
| 8 | DARE | F32 | 1024 × 512 | 90% | 3.426 | 2.605 | 0.398 | 2.065 | 1.675 |
| 8 | Dropout | F32 | 1024 × 512 | 10% | 3.330 | 2.997 | 0.549 | 1.739 | 1.565 |
| 8 | Backward | F32 | 1024 × 512 | 10% | 3.892 | 3.548 | 0.934 | 1.881 | 1.715 |
| 8 | DARE | F32 | 1024 × 512 | 50% | 7.020 | 2.591 | 0.391 | 2.077 | 1.669 |
| 8 | Dropout | F32 | 1024 × 512 | 50% | 6.520 | 4.633 | 0.536 | 1.730 | 1.570 |
| 8 | Backward | F32 | 1024 × 512 | 50% | 7.047 | 5.124 | 0.943 | 1.880 | 1.709 |
| 8 | DARE | F64 | 4096 × 16 | 90% | 0.442 | 0.335 | 0.115 | 0.393 | 0.372 |
| 8 | Dropout | F64 | 4096 × 16 | 10% | 0.477 | 0.444 | 0.176 | 0.384 | 0.305 |
| 8 | Backward | F64 | 4096 × 16 | 10% | 0.648 | 0.604 | 0.352 | 0.489 | 0.392 |
| 8 | DARE | F64 | 1024 × 512 | 90% | 3.397 | 2.450 | 0.417 | 1.879 | 1.773 |
| 8 | Dropout | F64 | 1024 × 512 | 10% | 3.426 | 3.159 | 0.584 | 1.753 | 1.604 |
| 8 | Backward | F64 | 1024 × 512 | 10% | 4.074 | 3.829 | 1.154 | 1.935 | 1.800 |
| 8 | DARE | F64 | 1024 × 512 | 50% | 6.853 | 2.439 | 0.430 | 1.882 | 1.796 |
| 8 | Dropout | F64 | 1024 × 512 | 50% | 6.669 | 4.744 | 0.576 | 1.747 | 1.613 |
| 8 | Backward | F64 | 1024 × 512 | 50% | 7.296 | 5.343 | 1.122 | 1.934 | 1.784 |

Build with Go 1.27.5 and repeat at the baseline with only
`nn/mask_training_bench_test.go` copied in, writing to `/tmp/before`.
The optional third argument takes a serial pilot binary.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/mask_compare.py /tmp/before /tmp/after
```

[Training mask trials and allocations](../internal/benchcompare/leadership/evidence/m2-mask-20270102/timings.csv)

## Checkpoint averaging on Apple M2 Pro, 2027-01-02

UniformSoup now sums independent tiles in FP64, preserving checkpoint
order. GreedySoup begins caching accepted sums once two checkpoints
have been accepted with at least two trials remaining. It folds the
last accepted checkpoint into the next pass and never subtracts a
rejected candidate. Each evaluation gets independent weights. Source
checkpoints must stay fixed during selection. The running sum retains
eight bytes per weight until selection finishes, which can increase
peak memory for large multi-tensor models.

Against `8a17c2054`, uniform averaging improved 1.37–93.56× and
greedy averaging improved 1.55–122.19×. For 32 BF16 adapters with all
trials accepted on eight workers, cumulative allocation per selection
fell from 21.65 to 4.87 MB. Scores are predetermined to isolate the
cost of averaging. These times exclude validation inference and I/O.

GoAI won 11 of 16 uniform and four of 32 greedy comparisons against
the fastest tested PyTorch 2.12.1 CPU variant. The largest lead was
11.79× for uniform averaging of 32 BF16 adapters on eight workers.
Longer 32-call trials measured 0.128 ms for GoAI and 1.332 ms for
the fastest PyTorch variant (10.44×). On one worker the same control
measured 0.411 vs 0.743 ms (1.81×). PyTorch itself ran faster with
one worker for this control.

Median milliseconds per call over eight alternating rounds of two
calls. Shape lists tensor count, rows and columns. Accept takes every
model and alternate rejects every second trial. Tile recomputes each
trial with the tiled mean. PyTorch uses pre-batched equal shapes and
the same selection order with FP64 or native running sums. Reuse
uses a stacked native mean for uniform averaging and reusable trial
storage for greedy selection. Native precision can round differently.

| Workers | Mode | Type | Models | Shape | Layout | Before | Tile | After | Torch FP64 | Native | Reuse |
|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | uniform | F16 | 8 | 1 × 1024 × 512 | dense | 24.405 | 0.944 | 0.967 | 1.907 | 0.324 | 1.609 |
| 1 | accept | F16 | 8 | 1 × 1024 × 512 | dense | 145.839 | 5.763 | 3.785 | 3.011 | 0.581 | 0.572 |
| 1 | alternate | F16 | 8 | 1 × 1024 × 512 | dense | 105.583 | 3.915 | 2.977 | 3.225 | 0.581 | 0.575 |
| 1 | uniform | BF16 | 8 | 1 × 1024 × 512 | dense | 23.944 | 0.924 | 0.927 | 2.060 | 1.616 | 1.626 |
| 1 | accept | BF16 | 8 | 1 × 1024 × 512 | dense | 141.186 | 5.577 | 3.423 | 4.597 | 2.279 | 2.280 |
| 1 | alternate | BF16 | 8 | 1 × 1024 × 512 | dense | 99.611 | 3.825 | 2.906 | 4.672 | 2.277 | 2.273 |
| 1 | uniform | F32 | 8 | 1 × 1024 × 512 | dense | 2.306 | 0.960 | 0.951 | 1.893 | 0.610 | 0.976 |
| 1 | accept | F32 | 8 | 1 × 1024 × 512 | dense | 14.112 | 6.205 | 3.746 | 3.054 | 0.940 | 0.934 |
| 1 | alternate | F32 | 8 | 1 × 1024 × 512 | dense | 9.678 | 3.634 | 2.657 | 3.185 | 0.941 | 0.941 |
| 1 | uniform | F64 | 8 | 1 × 1024 × 512 | dense | 2.671 | 1.443 | 1.307 | 1.239 | 1.226 | 2.000 |
| 1 | accept | F64 | 8 | 1 × 1024 × 512 | dense | 14.513 | 8.836 | 5.263 | 2.059 | 2.023 | 2.117 |
| 1 | alternate | F64 | 8 | 1 × 1024 × 512 | dense | 9.322 | 4.704 | 3.505 | 2.082 | 1.981 | 2.048 |
| 1 | uniform | BF16 | 32 | 1 × 4096 × 16 | adapter | 10.926 | 0.427 | 0.415 | 0.894 | 0.791 | 0.766 |
| 1 | accept | BF16 | 32 | 1 × 4096 × 16 | adapter | 194.696 | 7.422 | 1.593 | 2.184 | 1.194 | 1.170 |
| 1 | alternate | BF16 | 32 | 1 × 4096 × 16 | adapter | 112.605 | 4.162 | 1.418 | 2.184 | 1.191 | 1.168 |
| 1 | uniform | F32 | 8 | 1 × 512 × 512 | transpose | 9.308 | 2.725 | 2.616 | 3.179 | 1.697 | 1.768 |
| 1 | accept | F32 | 8 | 1 × 512 × 512 | transpose | 51.757 | 14.701 | 6.320 | 3.231 | 1.729 | 1.734 |
| 1 | alternate | F32 | 8 | 1 × 512 × 512 | transpose | 33.814 | 9.232 | 5.120 | 3.249 | 1.732 | 1.733 |
| 1 | uniform | F64 | 8 | 16 × 128 × 128 | dense | 1.173 | 0.615 | 0.518 | 0.610 | 0.610 | 0.988 |
| 1 | accept | F64 | 8 | 16 × 128 × 128 | dense | 6.691 | 3.658 | 2.677 | 0.950 | 0.941 | 0.939 |
| 1 | alternate | F64 | 8 | 16 × 128 × 128 | dense | 4.551 | 2.263 | 1.939 | 0.953 | 0.944 | 0.937 |
| 1 | uniform | F32 | 3 | 1 × 4096 × 16 | adapter | 0.117 | 0.059 | 0.052 | 0.108 | 0.041 | 0.053 |
| 1 | accept | F32 | 3 | 1 × 4096 × 16 | adapter | 0.564 | 0.174 | 0.163 | 0.168 | 0.063 | 0.060 |
| 1 | alternate | F32 | 3 | 1 × 4096 × 16 | adapter | 0.461 | 0.128 | 0.126 | 0.169 | 0.062 | 0.061 |
| 8 | uniform | F16 | 8 | 1 × 1024 × 512 | dense | 25.487 | 0.296 | 0.298 | 1.968 | 0.606 | 1.231 |
| 8 | accept | F16 | 8 | 1 × 1024 × 512 | dense | 152.860 | 2.121 | 1.840 | 3.334 | 1.169 | 1.148 |
| 8 | alternate | F16 | 8 | 1 × 1024 × 512 | dense | 109.336 | 1.788 | 1.792 | 3.357 | 1.154 | 1.112 |
| 8 | uniform | BF16 | 8 | 1 × 1024 × 512 | dense | 25.061 | 0.270 | 0.268 | 1.810 | 1.169 | 1.250 |
| 8 | accept | BF16 | 8 | 1 × 1024 × 512 | dense | 147.751 | 2.127 | 1.873 | 3.543 | 1.574 | 1.510 |
| 8 | alternate | BF16 | 8 | 1 × 1024 × 512 | dense | 104.860 | 1.724 | 1.701 | 3.713 | 1.533 | 1.501 |
| 8 | uniform | F32 | 8 | 1 × 1024 × 512 | dense | 2.572 | 0.333 | 0.287 | 1.878 | 0.828 | 0.893 |
| 8 | accept | F32 | 8 | 1 × 1024 × 512 | dense | 15.635 | 2.291 | 2.094 | 3.386 | 1.451 | 1.407 |
| 8 | alternate | F32 | 8 | 1 × 1024 × 512 | dense | 10.956 | 1.901 | 1.867 | 3.323 | 1.424 | 1.394 |
| 8 | uniform | F64 | 8 | 1 × 1024 × 512 | dense | 2.808 | 0.555 | 0.575 | 1.141 | 1.249 | 1.408 |
| 8 | accept | F64 | 8 | 1 × 1024 × 512 | dense | 15.587 | 3.599 | 2.958 | 1.992 | 2.004 | 1.956 |
| 8 | alternate | F64 | 8 | 1 × 1024 × 512 | dense | 10.095 | 2.634 | 2.423 | 2.038 | 1.952 | 1.946 |
| 8 | uniform | BF16 | 32 | 1 × 4096 × 16 | adapter | 11.254 | 0.168 | 0.155 | 3.537 | 1.993 | 1.832 |
| 8 | accept | BF16 | 32 | 1 × 4096 × 16 | adapter | 201.457 | 3.366 | 1.813 | 6.876 | 3.399 | 3.231 |
| 8 | alternate | BF16 | 32 | 1 × 4096 × 16 | adapter | 116.184 | 2.454 | 1.588 | 7.218 | 3.405 | 3.190 |
| 8 | uniform | F32 | 8 | 1 × 512 × 512 | transpose | 9.737 | 0.586 | 0.649 | 2.254 | 0.995 | 0.954 |
| 8 | accept | F32 | 8 | 1 × 512 × 512 | transpose | 54.227 | 4.139 | 2.490 | 3.152 | 1.472 | 1.339 |
| 8 | alternate | F32 | 8 | 1 × 512 × 512 | transpose | 35.439 | 3.180 | 2.212 | 3.153 | 1.446 | 1.377 |
| 8 | uniform | F64 | 8 | 16 × 128 × 128 | dense | 0.373 | 0.267 | 0.272 | 0.790 | 0.787 | 0.909 |
| 8 | accept | F64 | 8 | 16 × 128 × 128 | dense | 2.814 | 1.795 | 1.691 | 1.493 | 1.419 | 1.379 |
| 8 | alternate | F64 | 8 | 16 × 128 × 128 | dense | 2.273 | 1.362 | 1.462 | 1.489 | 1.440 | 1.347 |
| 8 | uniform | F32 | 3 | 1 × 4096 × 16 | adapter | 0.129 | 0.050 | 0.058 | 0.477 | 0.236 | 0.292 |
| 8 | accept | F32 | 3 | 1 × 4096 × 16 | adapter | 0.645 | 0.239 | 0.215 | 0.797 | 0.427 | 0.370 |
| 8 | alternate | F32 | 3 | 1 × 4096 × 16 | adapter | 0.587 | 0.189 | 0.185 | 0.784 | 0.395 | 0.387 |

Build with Go 1.27.5 and repeat at the baseline with only
`nn/soup_training_bench_test.go` copied in, writing to `/tmp/before`.
For the optional tile pilot, disable the accepted-sum cache and pass
the resulting binary as a third argument. For the longer control, set
steps to 32, filter subbenchmarks to `^uniform-bf16-32` and expect one
case per implementation.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/soup_compare.py /tmp/before /tmp/after
```

[Checkpoint averaging trials](../internal/benchcompare/leadership/evidence/m2-soup-20270102/timings.csv) · [Long adapter control](../internal/benchcompare/leadership/evidence/m2-soup-20270102/adapter.csv)

## TIES checkpoint merging on Apple M2 Pro, 2027-01-02

TIES merges fine-tunes by keeping each task's largest changes, electing
a sign for each weight and averaging the changes that agree. The new
implementation selects a magnitude threshold by counting leading bits
and refining only the bucket containing the cutoff. Equal magnitudes
retain their original index order. Small tensors and NaNs still use the
index comparator. At full density, bounded tiles replace all full-size
task vectors. Both densities accumulate the election and the two
possible means in model order.

Merging four FP16 fine-tunes of a 1,024 × 512 projection with eight
workers at 20% density fell from 59.59 to 4.34 ms. Allocation fell from
55.58 to 19.94 MB per merge. At full density it fell from 38.80 to
1.05 MB including the result. These are heap bytes allocated per call.
Trimmed merges still store one full vector per model, and the temporary
bucket size depends on the distribution of magnitudes.

Relative to `fea324208`, trimmed merges improved 2.33–13.72× and
untrimmed merges improved 3.41–31.97×. GoAI beat the faster tested
PyTorch 2.12.1 CPU implementation in all 28 cases by 1.46–5.62×.
The measurements exclude training and checkpoint I/O.

Median milliseconds per merge over eight rounds of two calls, reversing
implementation order each round. Shapes list parameter count, rows
and columns. The cutoff pilot trims in place with the original merge
loops. PyTorch starts with pre-batched weights. Stable uses FP64 deltas
and cumulative counts to preserve index priority at the cutoff. Native
uses the original dtype and unsorted top-k indices, which can select
different tied entries. Both use a scale of 0.9.

| Workers | Type | Shape | Layout | Kept | Before | Cutoff | After | Torch stable | Native |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | F16 | 1 × 1024 × 512 | dense | 20% | 60.089 | 38.206 | 16.744 | 40.776 | 29.426 |
| 1 | F16 | 1 × 1024 × 512 | dense | 100% | 30.047 | 29.456 | 4.748 | 9.577 | 7.115 |
| 1 | BF16 | 1 × 1024 × 512 | dense | 20% | 61.172 | 38.725 | 18.095 | 38.998 | 32.545 |
| 1 | BF16 | 1 × 1024 × 512 | dense | 100% | 29.463 | 28.227 | 4.599 | 9.914 | 10.252 |
| 1 | F32 | 1 × 1024 × 512 | dense | 20% | 45.833 | 22.180 | 16.024 | 38.815 | 28.914 |
| 1 | F32 | 1 × 1024 × 512 | dense | 100% | 14.531 | 13.943 | 4.267 | 9.446 | 7.551 |
| 1 | F64 | 1 × 1024 × 512 | dense | 20% | 47.378 | 22.905 | 15.469 | 38.254 | 32.131 |
| 1 | F64 | 1 × 1024 × 512 | dense | 100% | 14.796 | 13.851 | 3.637 | 8.963 | 8.996 |
| 1 | F32 | 1 × 4096 × 16 | adapter | 20% | 5.829 | 2.883 | 2.065 | 4.812 | 3.701 |
| 1 | F32 | 1 × 4096 × 16 | adapter | 100% | 2.017 | 1.797 | 0.541 | 1.128 | 0.916 |
| 1 | BF16 | 1 × 512 × 512 | transpose | 20% | 30.238 | 19.433 | 10.731 | 18.764 | 15.651 |
| 1 | BF16 | 1 × 512 × 512 | transpose | 100% | 14.679 | 14.397 | 3.003 | 5.062 | 5.236 |
| 1 | F64 | 32 × 128 × 128 | dense | 20% | 42.069 | 23.059 | 15.701 | 37.539 | 31.358 |
| 1 | F64 | 32 × 128 × 128 | dense | 100% | 14.384 | 13.527 | 3.638 | 8.994 | 9.045 |
| 8 | F16 | 1 × 1024 × 512 | dense | 20% | 59.589 | 37.901 | 4.344 | 13.129 | 9.371 |
| 8 | F16 | 1 × 1024 × 512 | dense | 100% | 29.793 | 29.482 | 0.933 | 3.835 | 2.514 |
| 8 | BF16 | 1 × 1024 × 512 | dense | 20% | 60.831 | 38.156 | 4.704 | 12.669 | 10.375 |
| 8 | BF16 | 1 × 1024 × 512 | dense | 100% | 29.299 | 28.830 | 0.916 | 4.013 | 3.261 |
| 8 | F32 | 1 × 1024 × 512 | dense | 20% | 45.814 | 22.542 | 4.245 | 12.807 | 9.595 |
| 8 | F32 | 1 × 1024 × 512 | dense | 100% | 15.068 | 14.554 | 0.912 | 3.847 | 2.676 |
| 8 | F64 | 1 × 1024 × 512 | dense | 20% | 47.542 | 22.499 | 4.026 | 12.475 | 10.740 |
| 8 | F64 | 1 × 1024 × 512 | dense | 100% | 15.260 | 14.648 | 0.939 | 3.310 | 3.490 |
| 8 | F32 | 1 × 4096 × 16 | adapter | 20% | 5.825 | 2.919 | 0.908 | 2.918 | 2.062 |
| 8 | F32 | 1 × 4096 × 16 | adapter | 100% | 1.954 | 1.797 | 0.181 | 1.163 | 1.019 |
| 8 | BF16 | 1 × 512 × 512 | transpose | 20% | 30.238 | 19.269 | 3.045 | 6.951 | 5.895 |
| 8 | BF16 | 1 × 512 × 512 | transpose | 100% | 14.763 | 14.279 | 0.759 | 2.490 | 2.094 |
| 8 | F64 | 32 × 128 × 128 | dense | 20% | 7.278 | 4.183 | 3.119 | 9.287 | 7.437 |
| 8 | F64 | 32 × 128 × 128 | dense | 100% | 3.252 | 2.780 | 0.845 | 3.525 | 3.482 |

With Go 1.27.5, build the test binary below and repeat at the baseline
with only `nn/ties_training_bench_test.go` copied in, writing to
`/tmp/before`. The two binaries reproduce the main comparison. The
optional third argument accepts an intermediate cutoff pilot.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/ties_compare.py /tmp/before /tmp/after
```

[Merge timings and allocations](../internal/benchcompare/leadership/evidence/m2-ties-20270102/timings.csv)

## Weight averaging on Apple M2 Pro, 2027-01-02

Exponential moving averages (EMA) and stochastic weight averaging
(SWA) now read half-precision weights in tiles and split large tensors
by independent weights. ARM64 vector operations keep the two EMA
products separately rounded and divide SWA differences by the actual
snapshot count. Transposed FP32 matrices use 32-row gathers. EMA and
Synaptic Intelligence share snapshot conversion. Export creates a
fresh contiguous tensor in the live parameter's dtype.

Against `c1987cb7b`, updates improved 1.88–47.91×, initialization
3.88–15.35× and export 5.31–38.73×. GoAI beat PyTorch 2.12.1 CPU
with FP64 state in all 28 updates. Against the faster tested variant
per case, GoAI won 14 of 28 updates by up to 2.53×, two of 14 exports
and zero of 14 initializations. Both rank-16 updates remain allocation
free. The large parallel updates allocate about 80 bytes per call.

Median microseconds over eight alternating rounds of 16 calls. Each
update switches between two weight tensors, excluding training. EMA
uses decay 0.999 and SWA starts with zero snapshots. Init builds the
EMA from the first tensor. Export reads the EMA after one update.
The offset fixture skips a leading row. Tile uses scalar averaging
with tiled conversion. Vector adds NEON before the final transpose
optimization. PyTorch FP64 uses multiply and add for EMA and a reusable
difference buffer for SWA. Native uses parameter-precision state with
`lerp_` and exports a same-dtype copy. Rounding can differ.

| Workers | Type | Shape | Layout | Phase | Before | Tile | Vector | After | Torch FP64 | Native |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | F16 | 1024 × 512 | dense | EMA | 2867.88 | 284.41 | 126.84 | 125.91 | 286.61 | 71.11 |
| 1 | F16 | 1024 × 512 | dense | SWA | 2887.93 | 286.40 | 163.69 | 163.83 | 436.25 | 71.11 |
| 1 | F16 | 1024 × 512 | dense | Init | 2992.23 | 332.02 | 223.58 | 226.25 | 74.46 | 22.73 |
| 1 | F16 | 1024 × 512 | dense | Export | 3703.00 | 125.99 | 124.49 | 124.04 | 53.15 | 22.03 |
| 1 | BF16 | 1024 × 512 | dense | EMA | 2872.93 | 281.48 | 124.41 | 124.34 | 281.79 | 125.75 |
| 1 | BF16 | 1024 × 512 | dense | SWA | 2881.75 | 287.39 | 159.56 | 159.47 | 432.58 | 127.06 |
| 1 | BF16 | 1024 × 512 | dense | Init | 2985.18 | 326.42 | 216.20 | 216.43 | 73.86 | 22.54 |
| 1 | BF16 | 1024 × 512 | dense | Export | 3224.19 | 120.52 | 119.48 | 121.00 | 218.49 | 22.73 |
| 1 | F32 | 1024 × 512 | dense | EMA | 340.89 | 286.10 | 108.05 | 108.29 | 273.81 | 73.55 |
| 1 | F32 | 1024 × 512 | dense | SWA | 292.10 | 303.68 | 130.92 | 131.09 | 422.07 | 73.83 |
| 1 | F32 | 1024 × 512 | dense | Init | 1226.19 | 277.93 | 205.03 | 202.77 | 66.60 | 43.66 |
| 1 | F32 | 1024 × 512 | dense | Export | 1150.34 | 124.51 | 122.01 | 122.60 | 63.17 | 42.63 |
| 1 | F64 | 1024 × 512 | dense | EMA | 331.69 | 271.58 | 123.95 | 123.80 | 209.66 | 146.57 |
| 1 | F64 | 1024 × 512 | dense | SWA | 285.88 | 298.81 | 126.24 | 126.71 | 361.63 | 148.11 |
| 1 | F64 | 1024 × 512 | dense | Init | 1225.93 | 188.95 | 191.04 | 189.47 | 87.49 | 86.90 |
| 1 | F64 | 1024 × 512 | dense | Export | 1194.51 | 185.62 | 188.62 | 186.16 | 84.73 | 84.10 |
| 1 | BF16 | 4096 × 16 | offset | EMA | 357.56 | 36.02 | 15.36 | 15.34 | 37.79 | 17.23 |
| 1 | BF16 | 4096 × 16 | offset | SWA | 358.54 | 35.11 | 19.67 | 19.57 | 54.93 | 17.24 |
| 1 | BF16 | 4096 × 16 | offset | Init | 381.98 | 50.82 | 37.02 | 36.13 | 10.57 | 3.96 |
| 1 | BF16 | 4096 × 16 | offset | Export | 399.43 | 11.93 | 11.89 | 11.97 | 29.43 | 3.83 |
| 1 | F32 | 4096 × 16 | dense | EMA | 37.59 | 31.45 | 13.14 | 13.06 | 35.63 | 9.71 |
| 1 | F32 | 4096 × 16 | dense | SWA | 30.50 | 31.72 | 16.09 | 16.10 | 54.13 | 9.66 |
| 1 | F32 | 4096 × 16 | dense | Init | 162.29 | 46.64 | 35.59 | 34.64 | 9.47 | 6.71 |
| 1 | F32 | 4096 × 16 | dense | Export | 146.13 | 19.42 | 19.90 | 19.70 | 9.10 | 6.59 |
| 1 | F32 | 512 × 512 | transpose | EMA | 1273.29 | 305.64 | 218.21 | 93.18 | 384.36 | 225.43 |
| 1 | F32 | 512 × 512 | transpose | SWA | 1278.87 | 309.24 | 230.22 | 104.35 | 422.83 | 225.71 |
| 1 | F32 | 512 × 512 | transpose | Init | 1342.93 | 325.78 | 283.05 | 156.46 | 190.59 | 95.76 |
| 1 | F32 | 512 × 512 | transpose | Export | 582.15 | 69.87 | 69.44 | 69.77 | 32.21 | 22.50 |
| 8 | F16 | 1024 × 512 | dense | EMA | 2785.96 | 91.58 | 60.71 | 61.03 | 169.15 | 55.62 |
| 8 | F16 | 1024 × 512 | dense | SWA | 2790.23 | 97.52 | 71.76 | 71.14 | 236.69 | 52.00 |
| 8 | F16 | 1024 × 512 | dense | Init | 2888.98 | 221.04 | 201.41 | 207.93 | 50.65 | 39.56 |
| 8 | F16 | 1024 × 512 | dense | Export | 3593.75 | 93.48 | 87.96 | 92.80 | 48.56 | 42.32 |
| 8 | BF16 | 1024 × 512 | dense | EMA | 2782.47 | 90.79 | 58.52 | 58.08 | 167.19 | 61.32 |
| 8 | BF16 | 1024 × 512 | dense | SWA | 2792.63 | 99.34 | 72.21 | 72.38 | 227.35 | 61.86 |
| 8 | BF16 | 1024 × 512 | dense | Init | 2881.09 | 211.41 | 195.06 | 187.64 | 49.57 | 41.39 |
| 8 | BF16 | 1024 × 512 | dense | Export | 3119.35 | 93.11 | 90.49 | 90.82 | 69.04 | 42.94 |
| 8 | F32 | 1024 × 512 | dense | EMA | 332.61 | 136.63 | 53.53 | 53.08 | 154.21 | 47.31 |
| 8 | F32 | 1024 × 512 | dense | SWA | 287.12 | 154.93 | 66.69 | 63.18 | 218.25 | 48.41 |
| 8 | F32 | 1024 × 512 | dense | Init | 1205.31 | 197.96 | 200.03 | 191.40 | 54.28 | 46.06 |
| 8 | F32 | 1024 × 512 | dense | Export | 1106.26 | 114.97 | 111.89 | 112.23 | 50.07 | 45.79 |
| 8 | F64 | 1024 × 512 | dense | EMA | 320.02 | 137.45 | 63.02 | 63.92 | 109.83 | 59.49 |
| 8 | F64 | 1024 × 512 | dense | SWA | 276.68 | 150.31 | 59.98 | 59.12 | 188.00 | 59.41 |
| 8 | F64 | 1024 × 512 | dense | Init | 1212.11 | 183.41 | 203.43 | 206.11 | 58.34 | 54.08 |
| 8 | F64 | 1024 × 512 | dense | Export | 1154.80 | 200.32 | 198.38 | 217.41 | 55.22 | 54.35 |
| 8 | BF16 | 4096 × 16 | offset | EMA | 350.18 | 34.72 | 16.35 | 16.24 | 104.51 | 40.62 |
| 8 | BF16 | 4096 × 16 | offset | SWA | 351.40 | 36.76 | 20.64 | 20.56 | 145.87 | 43.30 |
| 8 | BF16 | 4096 × 16 | offset | Init | 370.84 | 53.89 | 43.71 | 40.82 | 34.16 | 34.89 |
| 8 | BF16 | 4096 × 16 | offset | Export | 389.31 | 17.29 | 18.57 | 18.73 | 42.60 | 34.11 |
| 8 | F32 | 4096 × 16 | dense | EMA | 37.26 | 30.57 | 13.19 | 13.27 | 103.69 | 33.58 |
| 8 | F32 | 4096 × 16 | dense | SWA | 30.60 | 30.89 | 16.26 | 16.28 | 142.29 | 33.65 |
| 8 | F32 | 4096 × 16 | dense | Init | 157.51 | 48.67 | 42.67 | 40.58 | 32.58 | 34.39 |
| 8 | F32 | 4096 × 16 | dense | Export | 142.88 | 20.20 | 22.71 | 22.48 | 32.99 | 34.16 |
| 8 | F32 | 512 × 512 | transpose | EMA | 1237.19 | 99.20 | 81.13 | 55.49 | 230.65 | 73.57 |
| 8 | F32 | 512 × 512 | transpose | SWA | 1236.52 | 107.57 | 92.02 | 63.68 | 234.56 | 73.97 |
| 8 | F32 | 512 × 512 | transpose | Init | 1294.92 | 185.01 | 175.78 | 138.96 | 62.30 | 98.58 |
| 8 | F32 | 512 × 512 | transpose | Export | 557.88 | 76.72 | 74.94 | 68.26 | 39.28 | 43.21 |

Build with Go 1.27.5 and repeat at the baseline with only
`nn/weightavg_training_bench_test.go` copied in, writing to
`/tmp/before`. For the optional vector pilot, omit the branch calling
`foldTranspose`. For the tile pilot also set `done` in `foldTile` to
zero. Append the tile and vector binaries in that order to include
both pilots in the comparison.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/weightavg_compare.py /tmp/before /tmp/after
```

[Weight averaging trials and allocations](../internal/benchcompare/leadership/evidence/m2-weightavg-20270102/timings.csv)

## Fisher and MAS importance on Apple M2 Pro, 2027-01-02

Elastic Weight Consolidation estimates diagonal Fisher information from
mean squared gradients. Memory Aware Synapses (MAS) averages absolute
gradients. Both now divide large projections among workers by weight
and process each weight's samples in order. This preserves the rounding
to the first sample's dtype after every addition. Workers use bounded
conversion tiles and ARM64 vector instructions. Long lists of small
parameters can allocate outputs independently.

Median times improved 1.16–153.23× over `0aa85bd53`. GoAI beat the
fastest tested PyTorch 2.12.1 CPU variant in 23 of 28 cases, including
all 14 eight-worker cases. The largest lead was 9.11× for mixed MAS on
a rank-16 adapter. PyTorch won single-worker dense FP16 and FP32 for
both metrics and BF16 Fisher. These timings cover estimation after
gradients are available. They exclude training and gradient generation.

Median microseconds per estimate over eight samples. Shapes show the
number of tensors followed by rows and columns. Mixed cases alternate
FP32 and BF16, starting with FP32. The tile pilot used scalar updates
and serial output allocation. PyTorch FP64 converts for each update
and writes back after each sample. Native and foreach operate directly
on the gradient lists and can round differently. Each call creates
fresh output tensors.

| Workers | Statistic | Type | Shape | Layout | Before | Tile | After | Torch FP64 | Native | Foreach |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Fisher | F16 | 1 × 1024 × 512 | dense | 47900.3 | 2885.7 | 1657.1 | 3140.2 | 621.1 | 619.0 |
| 1 | MAS | F16 | 1 × 1024 × 512 | dense | 47881.2 | 3029.9 | 1804.8 | 3633.6 | 499.1 | 506.3 |
| 1 | Fisher | BF16 | 1 × 1024 × 512 | dense | 46146.7 | 2726.1 | 1512.0 | 4608.7 | 1071.2 | 1073.0 |
| 1 | MAS | BF16 | 1 × 1024 × 512 | dense | 46160.4 | 2888.7 | 1668.7 | 5116.7 | 2226.4 | 2232.1 |
| 1 | Fisher | F32 | 1 × 1024 × 512 | dense | 2393.1 | 2256.7 | 928.4 | 3060.6 | 705.8 | 708.0 |
| 1 | MAS | F32 | 1 × 1024 × 512 | dense | 2362.5 | 2357.1 | 1013.4 | 3555.9 | 951.9 | 958.3 |
| 1 | Fisher | F64 | 1 × 1024 × 512 | dense | 2353.8 | 2155.9 | 1409.0 | 1427.5 | 1428.9 | 1430.9 |
| 1 | MAS | F64 | 1 × 1024 × 512 | dense | 2191.1 | 1915.6 | 1178.7 | 1923.5 | 1926.5 | 1931.7 |
| 1 | Fisher | F32 | 1 × 4096 × 16 | mixed | 4693.1 | 285.1 | 127.8 | 405.8 | 179.2 | 180.4 |
| 1 | MAS | F32 | 1 × 4096 × 16 | mixed | 4701.4 | 300.8 | 144.2 | 469.1 | 188.5 | 194.9 |
| 1 | Fisher | BF16 | 1 × 512 × 512 | transpose | 23120.6 | 2611.4 | 1994.8 | 3897.6 | 2474.9 | 2475.1 |
| 1 | MAS | BF16 | 1 × 512 × 512 | transpose | 23243.2 | 2678.0 | 2067.6 | 4377.2 | 3299.2 | 3303.1 |
| 1 | Fisher | F64 | 32 × 128 × 128 | dense | 2092.8 | 2201.7 | 1457.4 | 1870.9 | 1759.9 | 1623.1 |
| 1 | MAS | F64 | 32 × 128 × 128 | dense | 1989.7 | 2121.1 | 1352.4 | 2547.7 | 2426.6 | 2287.2 |
| 8 | Fisher | F16 | 1 × 1024 × 512 | dense | 47874.0 | 481.1 | 325.4 | 2037.1 | 498.0 | 516.3 |
| 8 | MAS | F16 | 1 × 1024 × 512 | dense | 47841.4 | 491.3 | 329.6 | 2269.4 | 749.0 | 762.6 |
| 8 | Fisher | BF16 | 1 × 1024 × 512 | dense | 46089.3 | 455.2 | 300.8 | 2120.9 | 564.3 | 579.1 |
| 8 | MAS | BF16 | 1 × 1024 × 512 | dense | 46059.4 | 467.7 | 314.8 | 2498.2 | 995.8 | 1012.2 |
| 8 | Fisher | F32 | 1 × 1024 × 512 | dense | 2311.2 | 400.3 | 260.0 | 1864.2 | 477.8 | 480.3 |
| 8 | MAS | F32 | 1 × 1024 × 512 | dense | 2318.9 | 395.5 | 235.0 | 2223.4 | 802.8 | 824.8 |
| 8 | Fisher | F64 | 1 × 1024 × 512 | dense | 2269.0 | 557.2 | 501.9 | 664.9 | 657.7 | 656.6 |
| 8 | MAS | F64 | 1 × 1024 × 512 | dense | 2143.6 | 441.1 | 401.3 | 1097.0 | 1095.4 | 1109.7 |
| 8 | Fisher | F32 | 1 × 4096 × 16 | mixed | 4656.7 | 106.4 | 78.8 | 1225.1 | 582.0 | 590.0 |
| 8 | MAS | F32 | 1 × 4096 × 16 | mixed | 4672.4 | 106.4 | 77.4 | 1466.6 | 705.1 | 717.5 |
| 8 | Fisher | BF16 | 1 × 512 × 512 | transpose | 23087.8 | 432.1 | 358.4 | 2193.6 | 740.8 | 736.7 |
| 8 | MAS | BF16 | 1 × 512 × 512 | transpose | 23069.3 | 434.8 | 366.7 | 2702.1 | 1125.3 | 1133.8 |
| 8 | Fisher | F64 | 32 × 128 × 128 | dense | 762.8 | 619.3 | 404.1 | 1877.9 | 1765.7 | 1633.8 |
| 8 | MAS | F64 | 32 × 128 × 128 | dense | 431.2 | 476.3 | 371.9 | 2541.4 | 2426.1 | 2295.6 |

A separate 8,192-weight blocking experiment slowed all seven
single-worker Fisher cases. Limiting the mixed adapter to two or four
workers also lost to eight, so the final kernel streams each sample
and uses the shared worker pool.

With Go 1.27.5, build the test binary below and repeat at the baseline
with only `nn/importance_bench_test.go` copied in, writing to
`/tmp/before`. For the optional tile pilot, set `done` to zero in
`importanceAdd`, skip the independent output allocation branch in
`gradientImportance` and pass the binary as a third argument. Run the
comparison twice and pool the 16 rounds. Each round alternates the
order of implementations and measures four calls per case.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/importance_compare.py /tmp/before /tmp/after
```

[First run](../internal/benchcompare/leadership/evidence/m2-importance-20270102/timings.csv) · [Repeat](../internal/benchcompare/leadership/evidence/m2-importance-20270102/repeat.csv)

## Synaptic Intelligence on Apple M2 Pro, 2027-01-02

Synaptic Intelligence (SI) tracks how much each weight contributes to
loss reduction during continual fine-tuning. The previous task's anchor
is also the current task's starting point. Sharing that snapshot cuts
persistent FP64 state from 40 to 32 bytes per weight. For 524,288
weights, initialization allocations fell from 20 to 16 MiB plus metadata.

The step reads contiguous or strided matrix gradients in bounded tiles,
widens half inputs and updates independent slices of the FP64 state.
ARM64 uses the same fused multiply-subtract as the scalar compiler.
Narrow transposed FP32 gradients use the four-row gather from clipping.
Two-task tests compare the state bits to the original scalar walk.

On one and eight workers, the SI step improved 2.13–41.91× over
`bdedaf437`. It beat the faster tested PyTorch 2.12.1 CPU variant in
12 of 14 step cases, by up to 4.41×. Native PyTorch won single-worker
FP16 and narrowly won single-worker FP32 at 1,024 × 512. PyTorch also
won every initialization case. Both rank-16 steps kept zero Go heap
allocations. Large updates now allocate about 96 bytes for dispatch.

Median microseconds per operation from eight alternating rounds of 16
calls. Each step switches between two precomputed weight tensors,
excluding the underlying optimizer. Consolidation measures the task
boundary with zero initial path integral. The tile pilot precedes the
ARM64 kernel and narrow transpose gather. PyTorch uses a reusable
displacement tensor with `sub`, `addcmul_` and `copy_` for updates,
and `addcdiv_` for consolidation. Native state uses weight precision
and can round differently. The FP64 variant retains double state.

| Workers | Weight / grad | Shape | Phase | Before | Tile | After | Torch FP64 | Native |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | F16 / F16 | 1024 × 512 | Step | 3616.0 | 446.4 | 249.1 | 532.3 | 124.7 |
| 1 | F16 / F16 | 1024 × 512 | Init | 7454.4 | 610.6 | 607.5 | 288.5 | 79.4 |
| 1 | F16 / F16 | 1024 × 512 | Consolidate | 2977.6 | 610.6 | 613.0 | 770.2 | 3553.0 |
| 1 | BF16 / BF16 | 1024 × 512 | Step | 3770.6 | 423.1 | 229.6 | 533.4 | 320.2 |
| 1 | BF16 / BF16 | 1024 × 512 | Init | 7399.4 | 581.5 | 575.8 | 289.8 | 79.3 |
| 1 | BF16 / BF16 | 1024 × 512 | Consolidate | 3020.7 | 613.2 | 613.8 | 770.1 | 573.6 |
| 1 | F32 / F32 | 1024 × 512 | Step | 493.2 | 390.0 | 199.5 | 519.2 | 199.4 |
| 1 | F32 / F32 | 1024 × 512 | Init | 802.7 | 558.4 | 560.0 | 280.0 | 150.9 |
| 1 | F32 / F32 | 1024 × 512 | Consolidate | 704.4 | 590.5 | 588.6 | 788.9 | 346.5 |
| 1 | F64 / F64 | 1024 × 512 | Step | 568.5 | 394.6 | 246.1 | 445.5 | 443.7 |
| 1 | F64 / F64 | 1024 × 512 | Init | 544.1 | 454.4 | 456.9 | 302.1 | 302.2 |
| 1 | F64 / F64 | 1024 × 512 | Consolidate | 784.9 | 591.3 | 592.2 | 738.5 | 742.2 |
| 1 | F32 / BF16 (transposed grad) | 1024 × 512 | Step | 3567.5 | 689.8 | 533.8 | 1095.5 | 754.3 |
| 1 | BF16 / F32 (transposed grad) | 4096 × 16 | Step | 446.0 | 124.7 | 43.8 | 100.0 | 105.8 |
| 1 | F32 / F32 | 4096 × 16 | Step | 51.9 | 45.0 | 24.4 | 64.4 | 26.2 |
| 8 | F16 / F16 | 1024 × 512 | Step | 3608.3 | 128.8 | 104.3 | 312.1 | 128.2 |
| 8 | F16 / F16 | 1024 × 512 | Init | 7408.3 | 620.1 | 666.0 | 249.0 | 154.7 |
| 8 | F16 / F16 | 1024 × 512 | Consolidate | 2981.2 | 152.5 | 152.3 | 444.1 | 730.9 |
| 8 | BF16 / BF16 | 1024 × 512 | Step | 3766.9 | 117.7 | 89.9 | 303.5 | 161.2 |
| 8 | BF16 / BF16 | 1024 × 512 | Init | 7339.6 | 585.8 | 591.7 | 243.6 | 155.4 |
| 8 | BF16 / BF16 | 1024 × 512 | Consolidate | 3028.8 | 152.5 | 151.6 | 442.4 | 360.0 |
| 8 | F32 / F32 | 1024 × 512 | Step | 480.2 | 111.3 | 85.7 | 252.1 | 135.5 |
| 8 | F32 / F32 | 1024 × 512 | Init | 859.9 | 518.0 | 528.0 | 231.4 | 181.0 |
| 8 | F32 / F32 | 1024 × 512 | Consolidate | 699.2 | 149.6 | 149.8 | 420.9 | 314.1 |
| 8 | F64 / F64 | 1024 × 512 | Step | 421.8 | 120.1 | 118.1 | 183.4 | 180.0 |
| 8 | F64 / F64 | 1024 × 512 | Init | 572.3 | 500.0 | 498.6 | 245.6 | 248.0 |
| 8 | F64 / F64 | 1024 × 512 | Consolidate | 783.6 | 152.3 | 152.5 | 398.6 | 390.7 |
| 8 | F32 / BF16 (transposed grad) | 1024 × 512 | Step | 3563.8 | 168.8 | 144.0 | 414.2 | 294.0 |
| 8 | BF16 / F32 (transposed grad) | 4096 × 16 | Step | 444.4 | 125.5 | 44.3 | 195.6 | 217.1 |
| 8 | F32 / F32 | 4096 × 16 | Step | 56.7 | 44.7 | 23.7 | 171.3 | 94.4 |

With Go 1.27.5, build the binary below and repeat at the baseline
with only `nn/si_training_bench_test.go` copied in, writing to
`/tmp/before`. To reproduce the optional pilot, start the loop in
`siUpdate` at zero, gather strided gradients using only `loadStepRow`
and pass that binary as the third argument.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/si_compare.py /tmp/before /tmp/after
```

[SI timings and allocations](../internal/benchcompare/leadership/evidence/m2-si-20270102/timings.csv)

## Gradient clipping on Apple M2 Pro, 2027-01-01

`ClipGradNorm` now widens contiguous half gradients in tiles and gathers
strided matrices in logical order. For transposed projections, reading
four adjacent rows together reduces strided loads. The clipped gradient
is still a fresh contiguous tensor on each lookup. Its storage doubles
as the gather buffer, so changes to the source after the norm pass are
visible on the next read.

Compared with `8fb7de159`, transposed clipping improved 4.17–8.84× and
dense half clipping improved 1.16–1.20×. Dense FP32 and FP64 paths are
unchanged. The faster of the two PyTorch 2.12.1 CPU implementations won
all 24 cases. These measurements cover a norm and one clipped read,
excluding backpropagation and optimizer updates.

Median microseconds per call, eight alternating rounds of 24 calls.
Shapes describe storage before transposition. The tile pilot used the
general matrix gather throughout. PyTorch uses `torch.linalg.vector_norm`
and an out-of-place multiply into contiguous storage, either in native
precision or with FP64 conversion and a cast back. Neither guarantees
GoAI's reduction order. Native arithmetic may also change the scale.

| Workers | Type | Storage | Layout | Before | Tile | After | Torch FP64 | Native |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | F16 | 4096 × 16 | transpose | 855.3 | 146.4 | 133.0 | 94.5 | 104.0 |
| 1 | F16 | 1024 × 512 | transpose | 6984.6 | 1110.4 | 931.6 | 815.4 | 938.5 |
| 1 | F16 | 1024 × 512 | dense | 781.4 | 680.1 | 665.4 | 432.7 | 647.6 |
| 1 | BF16 | 4096 × 16 | transpose | 776.1 | 131.4 | 119.2 | 113.9 | 59.8 |
| 1 | BF16 | 1024 × 512 | transpose | 6227.8 | 1086.9 | 919.6 | 974.5 | 566.9 |
| 1 | BF16 | 1024 × 512 | dense | 777.4 | 659.3 | 670.7 | 593.5 | 198.2 |
| 1 | F32 | 4096 × 16 | transpose | 643.9 | 130.1 | 120.4 | 93.7 | 60.7 |
| 1 | F32 | 1024 × 512 | transpose | 5169.8 | 1006.0 | 873.5 | 814.0 | 448.1 |
| 1 | F32 | 1024 × 512 | dense | 569.6 | 558.9 | 566.0 | 435.1 | 160.1 |
| 1 | F64 | 4096 × 16 | transpose | 724.5 | 166.2 | 161.2 | 76.7 | 76.6 |
| 1 | F64 | 1024 × 512 | transpose | 5711.8 | 1208.4 | 1103.8 | 690.6 | 687.5 |
| 1 | F64 | 1024 × 512 | dense | 771.6 | 754.0 | 773.7 | 311.4 | 310.1 |
| 8 | F16 | 4096 × 16 | transpose | 852.8 | 151.5 | 139.4 | 168.0 | 113.7 |
| 8 | F16 | 1024 × 512 | transpose | 6960.0 | 891.4 | 787.1 | 496.0 | 206.7 |
| 8 | F16 | 1024 × 512 | dense | 732.9 | 614.7 | 612.4 | 420.0 | 168.4 |
| 8 | BF16 | 4096 × 16 | transpose | 781.7 | 139.4 | 124.9 | 171.8 | 77.4 |
| 8 | BF16 | 1024 × 512 | transpose | 6213.6 | 890.3 | 780.8 | 505.7 | 224.1 |
| 8 | BF16 | 1024 × 512 | dense | 732.0 | 616.2 | 610.7 | 433.0 | 174.9 |
| 8 | F32 | 4096 × 16 | transpose | 643.8 | 135.3 | 122.1 | 168.9 | 75.3 |
| 8 | F32 | 1024 × 512 | transpose | 5144.4 | 864.5 | 761.2 | 509.9 | 206.6 |
| 8 | F32 | 1024 × 512 | dense | 251.3 | 242.0 | 244.6 | 430.4 | 168.9 |
| 8 | F64 | 4096 × 16 | transpose | 718.3 | 172.0 | 172.3 | 89.2 | 90.1 |
| 8 | F64 | 1024 × 512 | transpose | 5664.7 | 1085.4 | 982.2 | 357.0 | 355.5 |
| 8 | F64 | 1024 × 512 | dense | 326.1 | 319.2 | 320.0 | 294.7 | 297.8 |

On eight workers, norm-only time accounted for 77–79% of full time on
the 1,024 × 512 transpose in a separate eight-round comparison with
128 calls per trial. Norm-only versus full medians were 618 vs 789 µs
for FP16, 615 vs 781 µs for BF16, 573 vs 743 µs for FP32 and 742 vs
959 µs for FP64. Computing independent subtotals can change whether
the threshold is crossed. The new paths preserve the previous running
sum across parameters and tiles.

With Go 1.27.5, build the test binary below and repeat at the baseline
with only `nn/clip_matrix_bench_test.go` copied in, writing to
`/tmp/before`. For the optional pilot binary, remove the `rs == 1`
branch of `gatherClip` and pass the binary as the third argument.
For the norm-only diagnostic, set the maximum to `1e30` and omit the
returned gradient lookup. Alternate it with the final binary using
`GOMAXPROCS=8`, `-test.run=^$`, `-test.benchtime=128x` and
`-test.bench=^BenchmarkClipMatrix$/1024x512-transpose`.

```sh
CGO_ENABLED=0 go test -c -o /tmp/after ./nn
python3 internal/benchcompare/clip_matrix_compare.py /tmp/before /tmp/after
```

[Clipping trials](../internal/benchcompare/leadership/evidence/m2-clip-matrix-20270101/timings.csv) · [Norm breakdown](../internal/benchcompare/leadership/evidence/m2-clip-matrix-20270101/norm.csv)

## Mixed embedding AdamW on Apple M2 Pro, 2027-01-01

Default Adam and AdamW keep FP64 moments even for half-precision
parameters. On ARM64 they now track untouched blocks like AdamF32.
For contiguous matrices with at least 262,144 elements, each byte of
history covers 256 elements. A block qualifies for decay alone only
when it has never needed a full update and every current gradient bit
is zero. A dense sample or a successful checkpoint restore disables
this shortcut. The benefit shrinks as training touches more rows.

On 24 sparse cases, median optimizer time improved 1.86–3.66× over
GoAI at `e6d0724b9` and 1.59–3.14× over the fastest tested PyTorch
2.12.1 CPU variant. These are short optimizer trajectories with dense
gradient storage, excluding model execution and gradient construction.
Final parameter hashes matched the baseline for all 16 fixtures on
eight workers after nine updates. Trajectory tests also check moment bits.

Median milliseconds per update. Each sparse case touches 128 rows,
either fixed or alternating between disjoint sets. Dense controls touch
all 4,096 rows. PyTorch FP64 uses fused AdamW with conversions into
FP64 working buffers and rounds weights back each step. Native fused
and foreach keep moments in parameter precision, so their arithmetic
can differ from GoAI.

| Workers | Type | Table | Rows | Before | After | Torch FP64 | Native fused | Foreach |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | F16 | 4096 × 128 | fixed | 0.531 | 0.204 | 0.760 | 0.327 | 0.446 |
| 1 | F16 | 32768 × 256 | fixed | 8.263 | 2.713 | 13.113 | 4.992 | 6.841 |
| 1 | F16 | 32768 × 256 | alternating | 8.446 | 2.828 | 12.941 | 5.017 | 6.781 |
| 1 | F16 | 4096 × 128 | dense | 0.522 | 0.519 | 0.760 | 0.327 | 0.443 |
| 1 | BF16 | 4096 × 128 | fixed | 0.515 | 0.195 | 0.940 | 0.485 | 0.898 |
| 1 | BF16 | 32768 × 256 | fixed | 8.334 | 2.543 | 15.317 | 7.600 | 14.235 |
| 1 | BF16 | 32768 × 256 | alternating | 8.403 | 2.557 | 15.429 | 7.544 | 14.087 |
| 1 | BF16 | 4096 × 128 | dense | 0.515 | 0.516 | 0.943 | 0.491 | 0.908 |
| 1 | F32 | 4096 × 128 | fixed | 0.536 | 0.150 | 0.755 | 0.274 | 0.534 |
| 1 | F32 | 32768 × 256 | fixed | 8.085 | 2.221 | 13.006 | 4.193 | 8.762 |
| 1 | F32 | 32768 × 256 | alternating | 8.085 | 2.212 | 12.963 | 4.122 | 8.620 |
| 1 | F32 | 4096 × 128 | dense | 0.509 | 0.506 | 0.757 | 0.276 | 0.532 |
| 1 | F64 | 4096 × 128 | fixed | 0.494 | 0.176 | 0.557 | 0.553 | 1.070 |
| 1 | F64 | 32768 × 256 | fixed | 7.742 | 2.878 | 8.543 | 8.384 | 17.356 |
| 1 | F64 | 32768 × 256 | alternating | 7.923 | 3.003 | 8.513 | 8.351 | 17.527 |
| 1 | F64 | 4096 × 128 | dense | 0.487 | 0.481 | 0.555 | 0.544 | 1.078 |
| 8 | F16 | 4096 × 128 | fixed | 0.308 | 0.105 | 0.566 | 0.247 | 0.883 |
| 8 | F16 | 32768 × 256 | fixed | 2.882 | 0.908 | 7.604 | 1.448 | 4.327 |
| 8 | F16 | 32768 × 256 | alternating | 2.989 | 0.965 | 7.206 | 1.558 | 4.136 |
| 8 | F16 | 4096 × 128 | dense | 0.321 | 0.276 | 0.757 | 0.225 | 0.878 |
| 8 | BF16 | 4096 × 128 | fixed | 0.258 | 0.115 | 0.803 | 0.253 | 1.294 |
| 8 | BF16 | 32768 × 256 | fixed | 2.898 | 0.807 | 7.834 | 2.079 | 6.046 |
| 8 | BF16 | 32768 × 256 | alternating | 2.641 | 0.853 | 7.232 | 2.215 | 5.682 |
| 8 | BF16 | 4096 × 128 | dense | 0.227 | 0.270 | 0.793 | 0.352 | 1.500 |
| 8 | F32 | 4096 × 128 | fixed | 0.267 | 0.131 | 0.753 | 0.265 | 1.261 |
| 8 | F32 | 32768 × 256 | fixed | 2.906 | 1.047 | 6.889 | 1.950 | 6.584 |
| 8 | F32 | 32768 × 256 | alternating | 2.965 | 1.085 | 6.696 | 2.030 | 5.786 |
| 8 | F32 | 4096 × 128 | dense | 0.220 | 0.301 | 0.914 | 0.291 | 0.924 |
| 8 | F64 | 4096 × 128 | fixed | 0.268 | 0.144 | 0.521 | 0.405 | 1.547 |
| 8 | F64 | 32768 × 256 | fixed | 3.543 | 1.839 | 4.003 | 3.881 | 10.700 |
| 8 | F64 | 32768 × 256 | alternating | 3.566 | 1.822 | 4.110 | 3.894 | 11.112 |
| 8 | F64 | 4096 × 128 | dense | 0.272 | 0.300 | 0.489 | 0.408 | 1.153 |

Native fused PyTorch wins five dense cases. The short eight-worker
dense runs varied substantially, including an FP32 slowdown from
0.220 to 0.301 ms. With 512 steps per trial and 16 alternating rounds
on eight workers, dense FP32 measured 136.6 → 136.2 µs, FP16
143.5 → 142.0 µs, BF16 140.9 → 145.2 µs and FP64 134.2 → 134.2 µs.
Dense gradients retire tracking during warmup.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nn`.
Repeat at the baseline with only `nn/adam_embedding_bench_test.go`
copied in and output to `/tmp/before`. Run the following twice and pool
the 16 rounds. Each round reverses the previous implementation order
and times eight steps after one warmup. For the longer dense control,
alternate the binaries from the nn directory with `GOMAXPROCS=8`,
`-test.run=^$`, `-test.bench=^BenchmarkAdamEmbedding$/4096x128-4096$`
and `-test.benchtime=512x`.

```sh
python3 internal/benchcompare/adam_embedding_compare.py /tmp/before /tmp/after
```

[First run](../internal/benchcompare/leadership/evidence/m2-adam-embedding-20270101/timings.csv) · [Repeat](../internal/benchcompare/leadership/evidence/m2-adam-embedding-20270101/repeat.csv) · [Long dense controls](../internal/benchcompare/leadership/evidence/m2-adam-embedding-20270101/dense.csv)

## Embedding AdamW on Apple M2 Pro, 2027-01-01

For a 32,768-row vocabulary, 128 input tokens can touch at most 0.39%
of the embedding rows. ARM64 AdamF32 now tracks which 256-element
blocks in large matrices have required a full update. If both moments
are known to be positive zero, NEON checks every gradient bit in the
block before applying just the weight decay. Any previous activity
requires the ordinary moment update even when the current gradient
is zero. A sample selects the algorithm only. It never authorizes
skipping arithmetic. Dense inputs retire tracking for that tensor.

Tracking uses one byte per block (32 KiB for 32,768 × 256), in addition
to the existing moments. Gains can shrink during training as more rows
become active. The scalar scan pilot lost on one worker, so other
architectures retain the existing update path.

Median milliseconds per complete eight-worker GPT training step on
the same initial FP32 weights. Arrows show previous → new. Each step
includes attention, loss, backpropagation and AdamW. PyTorch 2.12.1
uses causal scaled dot product attention and fused AdamW.

| Workload | Pure Go | GoAI Accelerate | PyTorch |
|---|---:|---:|---:|
| GPT | 89.858 → 89.665 | 48.635 → 48.126 | 50.590 |
| WideVocabulary | 29.482 → 28.717 | 17.864 → 17.088 | 18.659 |
| Short | 6.665 → 6.518 | 3.000 → 2.966 | 4.448 |
| Long | 32.003 → 31.908 | 13.315 → 13.181 | 14.791 |

Accelerate led PyTorch by 1.05–1.50×. Pure Go remained slower than
PyTorch. All four models matched their previous GoAI parameters byte
for byte after seven updates on both builds.

Isolated FP32 optimizer medians in milliseconds with dense gradient
storage. Torch columns show fused / foreach. The rotating case includes
clearing the old rows and filling the next batch. Other cases reuse
the same gradient. The final row is a fully active control.

| Table | Active rows | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---:|---:|---:|---:|---:|
| 4096 × 128 | 128 | 0.2275 → 0.0825 | 0.2633 / 0.5057 | 0.0900 → 0.0515 | 0.1176 / 0.4251 |
| 32768 × 256 | 128 | 3.5567 → 1.1505 | 3.8877 / 8.1480 | 1.3637 → 0.5822 | 1.4391 / 3.8990 |
| 32768 × 256 | 128 rotating | 3.6020 → 1.2696 | 3.9683 / 8.2067 | 1.3805 → 0.6678 | 1.4820 / 3.9910 |
| 32768 × 256 | 2048 | 3.5685 → 1.3533 | 3.8839 / 8.1381 | 1.3223 → 0.6547 | 1.4194 / 3.9101 |
| 32768 × 256 | 32768 | 3.5650 → 3.5912 | 3.9035 / 8.1467 | 1.3227 → 1.3189 | 1.4388 / 3.9688 |

Sparse cases improved 1.75–3.09× over prior GoAI. The dense control
took 0.7% longer at one worker and 0.3% less time at eight workers.
The [raw timings](../internal/benchcompare/leadership/evidence/m2-embedding-adam-20270101/timings.csv)
cover eight alternating rounds with 16 timed optimizer updates or
six GPT steps after one warmup, learning rate 0.001 and weight decay 0.1.

Use Go 1.27.5 to build `4657239e3` with the expanded
`nn/adam_f32_bench_test.go`, then repeat with the after suffix on this
revision. Export the fixtures once from the baseline.

```sh
CGO_ENABLED=0 go test -c -o /tmp/nn-before ./nn
CGO_ENABLED=0 go test -c -o /tmp/gpt-before ./internal/benchcompare
CGO_ENABLED=1 GOEXPERIMENT=simd go test -c -o /tmp/accel-before ./internal/benchcompare
fixtures=$(mktemp -d)
GOMAXPROCS=8 GOAI_BENCH_ADAMW_EXPORT="$fixtures" /tmp/gpt-before -test.run=^$ -test.bench=^BenchmarkCPUAdamWTraining$ -test.benchtime=1x
python3 internal/benchcompare/adam_f32_compare.py --embeddings /tmp/nn-before /tmp/nn-after /tmp/gpt-before /tmp/gpt-after "$fixtures" /tmp/accel-before /tmp/accel-after
```

## Wide vocabulary training on Apple M2 Pro, 2027-01-01

Two different allocations dominated a 32,768-token vocabulary training
step. The pure Go CPU backend packed the entire logit gradient into FP64
before multiplying by the transposed head. Accelerate allocated the dense
embedding gradient on the heap. The new AMX kernel packs each input once
per reduction block and carries FP64 tile sums in feature order, narrowing
only at the end. Both CPU builds now route embedding scatter through the
session allocator. The existing scratch and session limits still apply.

Median milliseconds and allocated MB per complete training step with
eight workers. Arrows show previous → new. Each run starts from the same
weights and includes loss, backward and FP32 AdamW. PyTorch 2.12.1 uses
causal scaled dot product attention and fused AdamW.

| Workload | Pure Go ms | Pure Go MB | Accelerate ms | Accelerate MB | PyTorch ms |
|---|---:|---:|---:|---:|---:|
| GPT | 89.749 → 89.667 | 1.601 → 1.596 | 48.600 → 48.304 | 23.513 → 15.114 | 50.379 |
| WideVocabulary | 33.728 → 29.416 | 36.393 → 1.015 | 18.141 → 17.837 | 35.235 → 1.507 | 19.606 |
| Short | 6.674 → 6.610 | 0.492 → 1.437 | 3.041 → 3.107 | 2.848 → 0.711 | 4.324 |
| Long | 32.041 → 32.094 | 3.164 → 5.205 | 13.239 → 13.473 | 13.826 → 9.444 | 14.727 |

WideVocabulary improved 1.15× on pure Go and 1.02× on Accelerate.
Accelerate led PyTorch on all four models. Pure Go remained slower.
Short and Long took 2.2% and 1.8% longer on Accelerate. In a separate
[24-step comparison](../internal/benchcompare/leadership/evidence/m2-wide-gradient-20270101/long.csv)
those two regressions were 0.5% and 1.1%. The allocation savings on
Accelerate include those shapes. All four models matched their respective
GoAI baselines byte for byte after seven updates on both CPU builds.

The isolated hidden gradient is dLogits × Wᵀ. The shape lists tokens,
vocabulary and hidden width. Times include result allocation. The pure
Go path accumulates FP32 products in FP64. Torch uses FP32 matmul.

| Shape | GoAI 1 worker ms | Torch 1 ms | GoAI 8 workers ms | Torch 8 ms | GoAI 8 workers MB |
|---|---:|---:|---:|---:|---:|
| 64 × 32768 × 128 | 3.934 → 3.554 | 1.340 | 2.562 → 2.516 | 1.198 | 0.8729 → 0.0333 |
| 128 × 32768 × 256 | 11.823 → 10.877 | 3.691 | 10.352 → 4.822 | 3.640 | 33.6945 → 0.1316 |
| 128 × 32771 × 256 | 11.130 → 10.495 | 3.685 | 9.658 → 4.789 | 3.590 | 33.6945 → 0.1316 |
| 256 × 16384 × 512 | 17.893 → 15.828 | 4.278 | 12.421 → 7.780 | 4.140 | 34.0878 → 0.5248 |
| 64 × 128256 × 128 | 20.316 → 10.665 | 3.725 | 16.910 → 8.161 | 3.709 | 77.2034 → 0.0333 |

All ten isolated medians improved, by up to 2.15× over prior GoAI.
PyTorch remained faster in all ten. The [raw timings](../internal/benchcompare/leadership/evidence/m2-wide-gradient-20270101/timings.csv)
cover eight alternating rounds with ten gradient products or six training
updates after warmup. Build with Go 1.27.5. Use `fd4cd98fc` with the
expanded `backend/cpu/logit_gradient_bench_test.go` for the CPU baseline.
The baseline GPT binaries came from `c43fdf27b` with identical training
code. Repeat the three builds on this revision using the after suffix.

```sh
CGO_ENABLED=0 go test -c -o /tmp/cpu-before ./backend/cpu
CGO_ENABLED=0 go test -c -o /tmp/gpt-before ./internal/benchcompare
CGO_ENABLED=1 GOEXPERIMENT=simd go test -c -o /tmp/accel-before ./internal/benchcompare
fixtures=$(mktemp -d)
GOMAXPROCS=8 GOAI_BENCH_ADAMW_EXPORT="$fixtures" /tmp/gpt-before -test.run=^$ -test.bench=^BenchmarkCPUAdamWTraining$ -test.benchtime=1x
python3 internal/benchcompare/wide_gradient_compare.py /tmp/cpu-before /tmp/cpu-after /tmp/gpt-before /tmp/gpt-after /tmp/accel-before /tmp/accel-after "$fixtures"
```

## FP32 AdamW and GPT training on Apple M2 Pro, 2027-01-01

The portable GPT session uses AdamWF32, which keeps both moments in FP32.
The ARM64 kernel now processes 16 coordinates at a time, issuing four
independent square roots before completing the first moment. Small tensors
and single-worker updates bypass the worker closure. Overlapping weight
and gradient slices follow scalar index order even if wrapped separately.

Median milliseconds per complete training step on eight workers. Each
GoAI column shows previous → new. Both revisions and PyTorch 2.12.1
start from identical FP32 weights, token IDs and targets. Timings include
the forward pass, mean cross-entropy, backward pass and optimizer update.
PyTorch uses causal scaled dot product attention and fused AdamW.

| Workload | Tokens | Width | Layers | Pure Go | GoAI Accelerate | PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| GPT | 256 | 512 | 6 | 90.360 → 89.611 | 48.968 → 49.037 | 50.525 |
| WideVocabulary | 128 | 256 | 2 | 34.038 → 33.728 | 18.401 → 18.451 | 19.666 |
| Short | 128 | 128 | 2 | 6.839 → 6.509 | 3.155 → 3.124 | 4.525 |
| Long | 512 | 256 | 2 | 32.262 → 31.843 | 13.360 → 13.347 | 14.857 |

Accelerate led PyTorch by 1.03–1.45× but moved less than 1% in either
direction against its own baseline. Pure Go improved 1.01–1.05× and
remained slower than PyTorch. After seven steps all four GoAI models
matched their respective previous builds byte for byte with both backends.
The separate [sandbox run](../internal/benchcompare/leadership/evidence/m2-adam-f32-20270101/fallback.csv)
could not use the normal M2 workspace and is excluded from these medians.

Isolated optimizer medians in milliseconds. Shape is parameter count ×
rows × columns. Torch columns show fused / foreach execution with the
same worker budget. GoAI uses serial execution below its parallel threshold.

| Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---:|---:|---:|---:|
| 64 × 1 × 512 | 0.01996 → 0.01639 | 0.15827 / 0.52822 | 0.02071 → 0.01651 | 2.06478 / 0.52873 |
| 1 × 4096 × 16 | 0.03054 → 0.02850 | 0.04817 / 0.09219 | 0.03078 → 0.02855 | 0.06678 / 0.31083 |
| 16 × 4096 × 16 | 0.50483 → 0.46248 | 0.54741 / 1.15504 | 0.50426 → 0.46213 | 0.67437 / 4.13114 |
| 1 × 513 × 515 | 0.12492 → 0.11448 | 0.14274 / 0.27055 | 0.05843 → 0.05615 | 0.08026 / 0.39345 |
| 1 × 1024 × 1024 | 0.50755 → 0.46679 | 0.52075 / 1.03643 | 0.13544 → 0.12905 | 0.13421 / 0.51190 |
| 1 × 4096 × 1024 | 1.99065 → 1.83037 | 2.01753 / 4.07130 | 0.61784 → 0.61261 | 0.67156 / 2.07162 |

For 64 small tensors the step dropped from 65 allocations to zero.
That case ran 32.02× faster than the faster eight-thread Torch control
and 9.66× faster at one thread. The difference includes Python and
thread dispatch. The largest matrix gained less than 1% at eight
workers against prior GoAI and ran 1.10× faster than fused Torch.

The [first run](../internal/benchcompare/leadership/evidence/m2-adam-f32-20270101/timings.csv)
and [repeat](../internal/benchcompare/leadership/evidence/m2-adam-f32-20270101/repeat.csv)
each include eight alternating rounds. The repeat added foreach for
isolated updates. Each round measures 64 optimizer updates or six GPT
steps after one warmup, with learning rate 0.001 and weight decay 0.1.

Use Go 1.27.5 to build `5771fff59` with `nn/adam_f32_bench_test.go`
added and the new revision. For each, substitute before or after for
the suffix in these commands. Export the fixtures once from the baseline.

```sh
CGO_ENABLED=0 go test -c -o /tmp/nn-before ./nn
CGO_ENABLED=0 go test -c -o /tmp/gpt-before ./internal/benchcompare
CGO_ENABLED=1 GOEXPERIMENT=simd go test -c -o /tmp/accel-before ./internal/benchcompare
fixtures=$(mktemp -d)
GOMAXPROCS=8 GOAI_BENCH_ADAMW_EXPORT="$fixtures" /tmp/gpt-before -test.run=^$ -test.bench=^BenchmarkCPUAdamWTraining$ -test.benchtime=1x
python3 internal/benchcompare/adam_f32_compare.py /tmp/nn-before /tmp/nn-after /tmp/gpt-before /tmp/gpt-after "$fixtures" /tmp/accel-before /tmp/accel-after
```

## Eight-lane AdamW on Apple M2 Pro, 2027-01-01

The two-lane ARM64 kernel took 81% of sampled CPU time for a BF16
update. The new loop handles four independent pairs, issuing variance
square roots before computing the first moment. It preserves the
different rounding orders for native and mixed inputs. Contiguous
half inputs can bypass temporary tiles on supported processors.
BF16 output requires native BF16 instructions and default floating-point
settings. NaN results leave the current group untouched for scalar replay.

Median milliseconds per update, previous GoAI → new GoAI. T marks a
transposed gradient. Torch shows PyTorch 2.12.1 fused AdamW with FP64
work buffers / parameter-precision state. Both include gradient
conversion where required. GoAI retains FP64 moments.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.0789 → 0.0614 | 0.1082 / 0.0594 | 0.0493 → 0.0398 | 0.1893 / 0.1098 |
| F32 | F16 | 1024 × 1024 | 1.2359 → 0.9640 | 1.5052 / 0.6632 | 0.2368 → 0.2352 | 0.5745 / 0.2389 |
| F32 | BF16 | 1024 × 1024 | 1.2350 → 0.9733 | 1.5218 / 0.6638 | 0.2332 → 0.2299 | 0.5755 / 0.2307 |
| F16 | F16 | 1024 × 1024 | 1.3828 → 0.9946 | 1.5219 / 0.6225 | 0.2594 → 0.2366 | 0.5651 / 0.1763 |
| BF16 | BF16 | 1024 × 1024 | 1.3595 → 0.9889 | 1.8156 / 0.9071 | 0.2546 → 0.2334 | 0.6057 / 0.2343 |
| BF16 | F32 | 1024 × 1024 | 1.2847 → 0.9718 | 1.8202 / 1.1565 | 0.2404 → 0.2320 | 0.6072 / 0.3197 |
| F64 | BF16 | 1024 × 1024 | 1.1699 → 0.9295 | 1.2235 / 1.2168 | 0.2304 → 0.2341 | 0.3969 / 0.4006 |
| F32 | F32 | 1024 × 1024 | 1.1218 → 0.9652 | 1.5409 / 0.5209 | 0.2213 → 0.2310 | 0.6080 / 0.1658 |
| F32 | F32 | 512 × 512 T | 0.4477 → 0.4157 | 0.5224 / 0.2391 | 0.1328 → 0.1307 | 0.2899 / 0.2190 |
| F32 | BF16 | 512 × 512 T | 0.4796 → 0.4474 | 0.5223 / 0.3135 | 0.1397 → 0.1320 | 0.2869 / 0.1510 |
| F16 | F32 | 1024 × 1024 | 1.2935 → 0.9625 | 1.5211 / 0.7522 | 0.2879 → 0.2290 | 0.6027 / 0.2466 |
| F64 | F64 | 1024 × 1024 | 1.0178 → 0.9216 | 1.2832 / 1.0446 | 0.2834 → 0.2626 | 0.4757 / 0.3142 |
| BF16 | BF16 | 4096 × 1024 | 5.4521 → 3.8826 | 7.2486 / 3.5654 | 1.1377 → 0.9012 | 2.7663 / 0.7184 |
| F32 | BF16 | 4096 × 1024 | 4.9186 → 3.8012 | 6.2002 / 2.5966 | 1.1129 → 0.9559 | 2.5389 / 0.9186 |

GoAI improved in 26 of 28 cases and beat the FP64 Torch control in
28. It recorded lower medians than both controls in 13, including
some differences below 1%. The largest gain over prior GoAI was 1.40×
for 4096 × 1024 BF16 on one worker. These CPU results measure only
optimizer updates.

At eight workers, 1024 × 1024 FP32 pairs and FP64 weights with BF16
gradients took 4.4% and 1.6% longer respectively. In eight additional
[alternating 250 ms trials](../internal/benchcompare/leadership/evidence/m2-adam-half-20270101/long.csv)
of the same binaries the new medians were 1.06× and 1.12× faster.
The direction of those two differences was sensitive to the run.

All 14 final parameter buffers matched prior GoAI byte for byte
after 13 steps. Maximum absolute differences were below 7e-16 for
FP64 Torch and 0.01966 for native state. Separate tests check both
unrounded moments at partial groups and block boundaries.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nn`.
Repeat for `/tmp/before` on `ed0dcb697` with the expanded
`nn/optim_mixed_bench_test.go`. Run
`python3 internal/benchcompare/half_convert_compare.py --adamw /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-adam-half-20270101/timings.csv)
cover eight alternating rounds with 12 timed steps after one warmup,
learning rate 1/1024 and weight decay 0.01.

## BF16 SGD on Apple M2 Pro, 2027-01-01

BF16 widening and narrowing accounted for 30% of CPU samples during
a single-worker momentum update. On Darwin ARM64 with native BF16
support and default floating-point control settings, SGD now loads
BF16 weights and BF16 or FP32 gradients directly. Each group retains
FP64 momentum and rounds the weight through FP32 before storing BF16.
A NaN leaves the entire group untouched for replay. Limiting assembly
calls to 4,096 elements improved parallel performance in the pilot.

Median milliseconds per update, previous GoAI → new GoAI. All weights
are BF16. Torch shows PyTorch 2.12.1 with FP64 work buffers / direct
BF16 tensor operations. The FP64 control uses fused momentum. The
BF16 control multiplies the velocity, adds the gradient and updates
the weights in place. Both controls use tensor addition for plain SGD.

| Update | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| SGD | BF16 | 4096 × 16 | 0.0314 → 0.0162 | 0.0652 / 0.0246 | 0.0308 → 0.0163 | 0.1495 / 0.0555 |
| SGD | F32 | 4096 × 16 | 0.0256 → 0.0150 | 0.0625 / 0.0338 | 0.0254 → 0.0147 | 0.1451 / 0.0961 |
| SGD | BF16 | 513 × 515 | 0.1231 → 0.0645 | 0.2600 / 0.0948 | 0.0606 → 0.0407 | 0.2188 / 0.0613 |
| SGD | F32 | 513 × 515 | 0.1029 → 0.0593 | 0.2583 / 0.1283 | 0.0534 → 0.0386 | 0.2123 / 0.1226 |
| SGD | BF16 | 1024 × 1024 | 0.4897 → 0.2521 | 1.0365 / 0.3774 | 0.1367 → 0.0882 | 0.3464 / 0.1588 |
| SGD | F32 | 1024 × 1024 | 0.4088 → 0.2313 | 1.0614 / 0.5135 | 0.1158 → 0.0830 | 0.3285 / 0.1908 |
| SGD | BF16 | 4096 × 1024 | 1.9634 → 1.0232 | 4.3588 / 1.5054 | 0.3426 → 0.2037 | 1.7963 / 0.5266 |
| SGD | F32 | 4096 × 1024 | 1.6380 → 0.9256 | 4.4257 / 2.1963 | 0.2919 → 0.2021 | 1.7979 / 0.7541 |
| Momentum | BF16 | 4096 × 16 | 0.0338 → 0.0188 | 0.1088 / 0.0604 | 0.0336 → 0.0190 | 0.2034 / 0.1590 |
| Momentum | F32 | 4096 × 16 | 0.0290 → 0.0180 | 0.1053 / 0.0702 | 0.0284 → 0.0179 | 0.2070 / 0.1972 |
| Momentum | BF16 | 513 × 515 | 0.1363 → 0.0775 | 0.3942 / 0.2306 | 0.0639 → 0.0472 | 0.2656 / 0.1945 |
| Momentum | F32 | 513 × 515 | 0.1152 → 0.0740 | 0.3847 / 0.2665 | 0.0582 → 0.0457 | 0.2477 / 0.2429 |
| Momentum | BF16 | 1024 × 1024 | 0.5357 → 0.3128 | 1.5188 / 0.9227 | 0.2214 → 0.1008 | 0.4399 / 0.4316 |
| Momentum | F32 | 1024 × 1024 | 0.4629 → 0.3004 | 1.5406 / 1.0567 | 0.1996 → 0.1016 | 0.4584 / 0.4169 |
| Momentum | BF16 | 4096 × 1024 | 2.1609 → 1.2819 | 6.2295 / 3.6959 | 0.6922 → 0.4440 | 2.3012 / 1.2765 |
| Momentum | F32 | 4096 × 1024 | 1.8738 → 1.2218 | 6.3623 / 4.3773 | 0.6388 → 0.5099 | 2.2293 / 1.4078 |

All 32 medians improved by 1.25–2.20× over previous GoAI. Against
the faster verified Torch control, ratios ranged from 1.47× to 11.01×.
The largest difference was the eight-worker 4096 × 16 momentum case
with FP32 gradients. These timings cover optimizer updates only.
After 13 steps all 16 GoAI parameter buffers matched prior GoAI byte
for byte and matched FP64 Torch. BF16 tensor operations differed by
at most 0.0009765625.

PyTorch's fused BF16 momentum kernel intermittently raised SIGBUS
during timing and output verification. One separate timing run completed
with isolated thread counts, but output verification failed to complete.
Its [unverified timings](../internal/benchcompare/leadership/evidence/m2-sgd-bf16-20270101/fused-unverified.csv)
are excluded above. In that run the fused BF16 kernel had a lower median
than GoAI for 4096 × 1024 BF16 gradients with eight workers.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nn`.
Repeat for `/tmp/before` on `302751731` with the expanded
`nn/optim_mixed_bench_test.go`. Run
`python3 internal/benchcompare/half_convert_compare.py --bf16-sgd /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-sgd-bf16-20270101/timings.csv)
cover eight alternating rounds with 12 measured steps after one warmup,
learning rate 1/1024 and momentum 0 or 0.9.

## BF16 conversion on Apple M2 Pro, 2027-01-01

Narrowing occupied 30% of CPU samples for a single-worker BF16
momentum update. Darwin ARM64 now uses BFCVTN when the operating
system reports BF16 support and floating-point settings are at their
defaults. The ARM64 fallback compares the discarded halfword with a
threshold adjusted for ties to even. Both paths preserve the upper
NaN payload and set the quiet bit.

Single-worker median nanoseconds for reusable buffers. Cells show
previous GoAI → integer NEON → native BF16 / PyTorch 2.12.1 `copy_`.
Sparse inputs contain 75% zeros. Tiny values are subnormal or zero.
Special inputs have a signaling NaN every 257 elements. PyTorch is
a throughput control with potentially different NaN handling. Python
dispatch contributes substantially to timings at 1,024 elements.

| Input | 1,024 | 65,539 | 1,048,576 |
|---|---:|---:|---:|
| normal | 159.4 → 122.1 → 41.5 / 766.0 | 10138.0 → 7821.0 → 3877.0 / 15117.1 | 162916.5 → 125573.5 → 61714.0 / 233143.2 |
| sparse | 159.2 → 121.8 → 41.5 / 764.5 | 10139.0 → 7860.0 → 3863.5 / 15127.8 | 162996.0 → 123187.5 → 61650.0 / 233261.7 |
| tiny | 159.2 → 121.8 → 41.5 / 765.3 | 10140.5 → 7705.0 → 3861.0 / 15118.8 | 162577.0 → 123802.5 → 61377.0 / 232709.0 |
| ties | 159.4 → 121.8 → 41.5 / 764.9 | 10144.0 → 7693.0 → 3866.0 / 15117.1 | 162490.5 → 126473.0 → 61482.0 / 232851.6 |
| special | 159.5 → 121.9 → 41.5 / 764.1 | 10144.5 → 7875.0 → 3861.0 / 15123.4 | 162485.0 → 126573.5 → 61410.0 / 232851.6 |

Median milliseconds per update of 1024 × 1024 BF16 weights. GoAI
columns show previous → new. Torch columns show FP64 work buffers /
BF16 state, including gradient conversion where required. AdamW and
momentum use fused PyTorch optimizers. SGD and Lion use tensor operations.

| Optimizer | Gradient | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---:|---:|---:|---:|
| AdamW | BF16 | 1.489 → 1.368 | 1.812 / 0.906 | 0.274 → 0.256 | 0.537 / 0.190 |
| AdamW | F32 | 1.404 → 1.282 | 1.819 / 1.137 | 0.256 → 0.240 | 0.559 / 0.255 |
| SGD | BF16 | 0.618 → 0.492 | 1.007 / 0.365 | 0.153 → 0.136 | 0.343 / 0.124 |
| SGD | F32 | 0.538 → 0.412 | 1.000 / 0.505 | 0.142 → 0.115 | 0.320 / 0.190 |
| Momentum | BF16 | 0.673 → 0.547 | 1.512 / 0.345 | 0.226 → 0.210 | 0.419 / 0.121 |
| Momentum | F32 | 0.598 → 0.473 | 1.514 / 0.580 | 0.213 → 0.198 | 0.422 / 0.205 |
| Lion | BF16 | 1.150 → 1.019 | 2.648 / 2.039 | 0.220 → 0.204 | 1.019 / 0.853 |
| Lion | F32 | 1.041 → 0.918 | 2.701 / 2.363 | 0.208 → 0.189 | 1.090 / 0.874 |

All 16 optimizer medians improved by 1.07–1.31× over prior GoAI.
GoAI beat the FP64 control in all cases and both controls in nine.
After 13 steps, all eight GoAI buffers matched prior GoAI byte for
byte with either dispatch and matched the FP64 Torch control.
Maximum absolute differences from BF16 Torch reached 0.025390625.

Use Go 1.27.5 to build `6f16c717d` with the expanded
`internal/half/convert_bench_test.go`, then build this revision.
Run `CGO_ENABLED=0 go test -c -o /tmp/half-after ./internal/half` and
`CGO_ENABLED=0 go test -c -o /tmp/nn-after ./nn` for each revision,
using `before` in the output paths for the baseline. For the two
`integer` binaries, use an overlay making `tryNativeBF16` return
false. From the repository root run
`python3 internal/benchcompare/half_convert_compare.py --bf16 /tmp/half-before /tmp/half-after /tmp/nn-before /tmp/nn-after /tmp/half-integer /tmp/nn-integer`.
The [raw timings](../internal/benchcompare/leadership/evidence/m2-bf16-convert-20270101/timings.csv)
cover eight alternating rounds, 50 ms Go conversion benchmarks and
12 optimizer steps after one warmup. An earlier interrupted comparison
was excluded.

## FP16 conversion on Apple M2 Pro, 2027-01-01

Previously one zero or subnormal in a 32-value group forced the entire
group through the integer widening routine. With default floating-point
settings, Darwin ARM64 now widens all groups without NaNs in hardware.
The integer routine preserves NaN payloads. Narrowing canonicalizes
signed NaNs after conversion, operating on eight half words per vector.

Single-worker median nanoseconds for reusable buffers. Each cell gives
previous GoAI → new GoAI / PyTorch 2.12.1 `copy_`. Sparse inputs contain
75% zeros. Tiny inputs use subnormal magnitudes and zeros. Special
inputs include a NaN every 257 elements. Python dispatch is included
and has a large effect on the 1,024-element timings. PyTorch conversion
is a throughput control and can handle NaN payloads differently.

| Operation | Input | 1,024 | 65,539 | 1,048,576 |
|---|---|---:|---:|---:|
| Widen | normal | 77.0 → 58.8 / 761.1 | 4829.5 → 3688.5 / 9243.9 | 75555.5 → 61084.5 / 139556.0 |
| Widen | sparse | 276.5 → 59.2 / 774.6 | 17325.0 → 3563.0 / 9401.0 | 276874.0 → 60468.0 / 138533.2 |
| Widen | tiny | 276.6 → 59.3 / 749.6 | 17320.5 → 3562.0 / 9500.6 | 277054.0 → 60534.0 / 139742.8 |
| Widen | special | 100.8 → 85.1 / 750.0 | 6323.0 → 5298.0 / 9503.2 | 101052.5 → 84523.0 / 139132.2 |
| Narrow | normal | 112.8 → 58.7 / 743.0 | 7095.5 → 3863.0 / 8491.5 | 113350.5 → 61664.0 / 127175.1 |
| Narrow | sparse | 112.5 → 58.8 / 742.6 | 7098.5 → 3794.5 / 8672.5 | 113532.5 → 61210.0 / 125985.7 |
| Narrow | tiny | 112.5 → 58.8 / 742.1 | 7099.0 → 3867.5 / 8671.5 | 113723.5 → 61670.0 / 126986.3 |
| Narrow | special | 112.5 → 58.0 / 741.5 | 7102.5 → 3870.0 / 8672.6 | 113345.5 → 61621.5 / 128197.9 |

The following table shows median milliseconds for a warmed optimizer
step with 1024 × 1024 FP16 gradients. Torch runs the repository's FP64
work-buffer controls with a cast back to weight precision each step.
AdamW and momentum use fused optimizers. SGD and Lion use tensor
operations. These timings exclude forward and backward passes.

| Optimizer | Weight | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---:|---:|---:|---:|
| AdamW | F32 | 1.248 → 1.229 | 1.512 | 0.332 → 0.323 | 0.656 |
| AdamW | F16 | 1.457 → 1.391 | 1.500 | 0.376 → 0.354 | 0.633 |
| SGD | F32 | 0.393 → 0.351 | 0.669 | 0.115 → 0.105 | 0.315 |
| SGD | F16 | 0.297 → 0.303 | 0.665 | 0.182 → 0.144 | 0.315 |
| Momentum | F32 | 0.459 → 0.409 | 1.195 | 0.251 → 0.240 | 0.522 |
| Momentum | F16 | 0.665 → 0.562 | 1.184 | 0.297 → 0.275 | 0.503 |
| Lion | F32 | 0.905 → 0.869 | 2.336 | 0.247 → 0.237 | 1.177 |
| Lion | F16 | 1.119 → 1.028 | 2.341 | 0.298 → 0.276 | 1.210 |

Sparse widening improved 4.58× at 1,048,576 values. Fifteen optimizer
medians improved, by up to 1.26×. Single-worker FP16 SGD uses a separate
direct path and took 1.8% longer. All eight final buffers matched prior
GoAI byte for byte and matched the FP64 Torch control after 13 updates.

Use Go 1.27.5 to build `d034dda85` with the added
`internal/half/convert_bench_test.go`, then build this revision.
For each revision, run `CGO_ENABLED=0 go test -c -o /tmp/half-after ./internal/half`
and `CGO_ENABLED=0 go test -c -o /tmp/nn-after ./nn`, substituting
`before` in the output paths for the baseline. From the repository root run
`python3 internal/benchcompare/half_convert_compare.py /tmp/half-before /tmp/half-after /tmp/nn-before /tmp/nn-after`.
The [raw timings](../internal/benchcompare/leadership/evidence/m2-half-convert-20270101/timings.csv)
cover eight alternating rounds, 50 ms Go conversion benchmarks and
12 optimizer steps per trial after one warmup step.

## ARM64 Grokfast on Apple M2 Pro, 2027-01-01

For one worker, the filter loop and FP16 conversions accounted for
75% of EMA samples and 81% of moving-average samples. The new NEON
kernels update eight elements at a time with FP64 state and arithmetic.
On Darwin ARM64, a single contiguous FP16 range can bypass the temporary
tiles for steady-state filters and plain SGD. Parallel FP16 updates
kept the tiled conversion path after the direct variant lost in trials.
NaN results leave their group untouched for scalar replay.

Median milliseconds per filtered SGD step, previous GoAI → new GoAI.
EMA denotes the exponential average, MA the four-step window used for
timing, and T a transposed gradient. Torch columns show eager
PyTorch 2.12.1 with FP64 / parameter-precision state. Both controls
reuse buffers and round the filtered gradient to parameter precision.

| Filter | Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---|---:|---:|---:|---:|
| EMA | F32 | BF16 | 4096 × 16 | 0.067 → 0.042 | 0.103 / 0.042 | 0.071 → 0.045 | 0.314 / 0.163 |
| EMA | F32 | F16 | 1024 × 1024 | 1.181 → 0.754 | 1.887 / 0.614 | 0.349 → 0.306 | 0.998 / 0.304 |
| EMA | F32 | BF16 | 1024 × 1024 | 1.122 → 0.701 | 1.890 / 0.614 | 0.324 → 0.314 | 0.997 / 0.298 |
| EMA | F16 | F16 | 1024 × 1024 | 1.573 → 0.655 | 1.795 / 0.265 | 0.349 → 0.293 | 0.841 / 0.201 |
| EMA | BF16 | BF16 | 1024 × 1024 | 1.592 → 1.190 | 2.391 / 1.242 | 0.352 → 0.298 | 0.909 / 0.410 |
| EMA | BF16 | F32 | 1024 × 1024 | 1.523 → 1.106 | 2.395 / 1.473 | 0.343 → 0.289 | 0.972 / 0.480 |
| EMA | F64 | BF16 | 1024 × 1024 | 1.435 → 1.028 | 1.144 / 1.148 | 0.432 → 0.426 | 0.478 / 0.462 |
| EMA | F32 | F32 | 1024 × 1024 | 1.064 → 0.635 | 1.880 / 0.473 | 0.312 → 0.306 | 1.073 / 0.235 |
| EMA | F32 | F32 | 512 × 512 T | 0.427 → 0.324 | 0.551 / 0.436 | 0.156 → 0.145 | 0.455 / 0.221 |
| EMA | F32 | BF16 | 512 × 512 T | 0.454 → 0.351 | 0.550 / 0.288 | 0.167 → 0.152 | 0.450 / 0.225 |
| MA | F32 | BF16 | 4096 × 16 | 0.099 → 0.055 | 0.121 / 0.050 | 0.102 → 0.058 | 0.346 / 0.189 |
| MA | F32 | F16 | 1024 × 1024 | 1.678 → 0.993 | 2.177 / 0.756 | 0.423 → 0.326 | 1.148 / 0.361 |
| MA | F32 | BF16 | 1024 × 1024 | 1.610 → 0.934 | 2.185 / 0.755 | 0.380 → 0.361 | 1.151 / 0.361 |
| MA | F16 | F16 | 1024 × 1024 | 2.208 → 0.830 | 2.098 / 0.305 | 0.433 → 0.345 | 1.009 / 0.241 |
| MA | BF16 | BF16 | 1024 × 1024 | 2.166 → 1.500 | 2.696 / 1.487 | 0.427 → 0.340 | 1.063 / 0.479 |
| MA | BF16 | F32 | 1024 × 1024 | 2.023 → 1.327 | 2.696 / 1.716 | 0.409 → 0.322 | 1.124 / 0.548 |
| MA | F64 | BF16 | 1024 × 1024 | 1.990 → 1.443 | 1.448 / 1.447 | 0.463 → 0.427 | 0.648 / 0.640 |
| MA | F32 | F32 | 1024 × 1024 | 1.600 → 0.867 | 2.178 / 0.620 | 0.379 → 0.367 | 1.222 / 0.303 |
| MA | F32 | F32 | 512 × 512 T | 0.800 → 0.651 | 0.628 / 0.540 | 0.211 → 0.193 | 0.481 / 0.344 |
| MA | F32 | BF16 | 512 × 512 T | 0.825 → 0.677 | 0.625 / 0.324 | 0.212 → 0.197 | 0.480 / 0.261 |

On one worker, FP16 EMA improved 2.40× and FP16 MA improved 2.66×
over prior GoAI. On eight workers those gains were 1.19× and 1.25×.
GoAI recorded lower medians than both Torch controls in 20 of 40
cases, including some differences below 1%. The largest lead was 3.60×
for the rank-16 EMA adapter. Native FP16 Torch still led on both worker
counts. These timings cover gradient filtering and SGD only.

All 20 parameter buffers matched prior GoAI byte for byte after ten
updates. Tests check all finite binary16 inputs, signed zero, FP64
accumulation and replay before a group containing a NaN commits.

Use Go 1.27.5 to build `9fcfeb9d0` and this revision with
`CGO_ENABLED=0 go test -c -o /tmp/before ./nn` and
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` respectively.
Run `python3 internal/benchcompare/grokfast_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-grokfast-neon-20270101/timings.csv)
cover eight alternating rounds, four warmup updates and six timed
steps per trial with alternating gradients and learning rate 1/1024.

## Mixed Grokfast on Apple M2 Pro, 2027-01-01

Scalar tensor reads, writes and index calculations took over half of
the sampled CPU time in the BF16 moving-average filter. Both filters
now update state and emit amplified gradients in one tiled pass.
The exponential average and window sum remain FP64. Each raw history
slot starts in parameter precision and widens when needed, including
when switching between FP16 and BF16. Eviction still subtracts the old
gradient before adding the current one.

For a 4096 × 16 adapter with the default 100-step window, median
constructor allocation fell from 50.63 to 13.15 MiB in BF16 and
50.75 to 25.77 MiB in FP32. FP64 rose from 51.00 to 51.02 MiB due to
slot metadata. Mixed inputs can allocate wider slots during training.

Median milliseconds per filtered SGD step, previous GoAI → new GoAI.
EMA denotes the exponential average, MA the four-step window used for
timing, and T a transposed gradient. Torch columns show eager
PyTorch 2.12.1 with FP64 / parameter-precision state. Both controls
reuse buffers and round the filtered gradient to parameter precision.

| Filter | Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---|---:|---:|---:|---:|
| EMA | F32 | BF16 | 4096 × 16 | 0.518 → 0.072 | 0.102 / 0.044 | 0.515 → 0.075 | 0.299 / 0.160 |
| EMA | F32 | F16 | 1024 × 1024 | 8.084 → 1.247 | 1.956 / 0.625 | 7.814 → 0.386 | 1.181 / 0.397 |
| EMA | F32 | BF16 | 1024 × 1024 | 8.415 → 1.175 | 1.930 / 0.630 | 8.201 → 0.377 | 1.148 / 0.376 |
| EMA | F16 | F16 | 1024 × 1024 | 10.232 → 1.659 | 1.826 / 0.263 | 9.700 → 0.419 | 1.047 / 0.175 |
| EMA | BF16 | BF16 | 1024 × 1024 | 9.378 → 1.680 | 2.432 / 1.285 | 8.770 → 0.415 | 1.158 / 0.579 |
| EMA | BF16 | F32 | 1024 × 1024 | 8.754 → 1.595 | 2.456 / 1.514 | 8.241 → 0.412 | 1.269 / 0.666 |
| EMA | F64 | BF16 | 1024 × 1024 | 8.464 → 1.497 | 1.178 / 1.158 | 8.404 → 0.492 | 0.658 / 0.637 |
| EMA | F32 | F32 | 1024 × 1024 | 1.309 → 1.098 | 1.915 / 0.478 | 1.180 → 0.382 | 1.133 / 0.349 |
| EMA | F32 | F32 | 512 × 512 T | 1.890 → 0.431 | 0.551 / 0.434 | 1.851 → 0.177 | 0.407 / 0.247 |
| EMA | F32 | BF16 | 512 × 512 T | 2.085 → 0.474 | 0.561 / 0.286 | 2.067 → 0.170 | 0.411 / 0.236 |
| MA | F32 | BF16 | 4096 × 16 | 0.453 → 0.102 | 0.125 / 0.050 | 0.454 → 0.103 | 0.328 / 0.207 |
| MA | F32 | F16 | 1024 × 1024 | 7.495 → 1.717 | 2.291 / 0.755 | 7.695 → 0.475 | 1.381 / 0.471 |
| MA | F32 | BF16 | 1024 × 1024 | 7.396 → 1.652 | 2.249 / 0.765 | 7.755 → 0.474 | 1.303 / 0.442 |
| MA | F16 | F16 | 1024 × 1024 | 13.928 → 2.279 | 2.151 / 0.306 | 14.796 → 0.562 | 1.239 / 0.236 |
| MA | BF16 | BF16 | 1024 × 1024 | 13.058 → 2.277 | 2.775 / 1.517 | 13.665 → 0.546 | 1.324 / 0.664 |
| MA | BF16 | F32 | 1024 × 1024 | 8.254 → 2.090 | 2.816 / 1.751 | 8.230 → 0.520 | 1.367 / 0.717 |
| MA | F64 | BF16 | 1024 × 1024 | 12.188 → 2.025 | 1.530 / 1.482 | 12.134 → 0.551 | 0.806 / 0.866 |
| MA | F32 | F32 | 1024 × 1024 | 2.633 → 1.640 | 2.250 / 0.635 | 2.896 → 0.473 | 1.412 / 0.411 |
| MA | F32 | F32 | 512 × 512 T | 1.734 → 0.855 | 0.634 / 0.556 | 1.788 → 0.260 | 0.499 / 0.365 |
| MA | F32 | BF16 | 512 × 512 T | 1.820 → 0.866 | 0.629 / 0.323 | 2.103 → 0.264 | 0.524 / 0.246 |

On eight workers, BF16 EMA improved 21.12× and BF16 MA improved
25.05× over previous GoAI. GoAI beat the faster Torch control in
13 of 40 cases. Native Torch retained a substantial lead on FP16.
These CPU results exclude the model forward and backward passes.

All 20 parameter buffers matched prior GoAI byte for byte after ten
updates. Maximum absolute differences were below 6e-17 against FP64
Torch and at most 0.00390625 against native state. Separate tests
compare unrounded state through warmup, precision changes, missing
gradients and window eviction.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nn`.
Repeat for `/tmp/before` on `ca439e43e` with the updated
`nn/optim_mixed_bench_test.go` and `nn/grokfast_memory_bench_test.go`.
Run `python3 internal/benchcompare/grokfast_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-grokfast-20270101/timings.csv)
cover eight alternating rounds, four warmup updates and six timed
steps per trial with alternating gradients and learning rate 1/1024.

## Safetensors checkpoint I/O on Apple M2 Pro, 2027-01-01

System calls accounted for 63% of sampled CPU time during a warm AdamW
restore. On files with at least 2 MiB of payload, workers can read
independent ranges directly into validated tensor storage. Smaller
tensors share a batch. Streams remain sequential. On little-endian
hosts, saves write bounded slices of contiguous tensor data directly.
Slices cover only the logical view, even when its backing allocation
extends past the last element.

Median milliseconds per operation, previous GoAI → new GoAI. Shape
means tensor count × rows × columns. Single reads the first tensor.
AdamW counts parameters, each with two FP64 moments, and includes
loading and restoring optimizer state. Files are warm in the OS cache.
Writes include file creation and close with no forced disk flush.

The comparison uses safetensors 0.8.0 and PyTorch 2.12.1. Full and
single-tensor Python reads clone the mapped results into independent
storage. AdamW copies the loaded values into preallocated state.
These results do not measure lazy mapping or cold disk latency.

| Operation | Shape | GoAI 1 worker | Python 1 | GoAI 8 workers | Python 8 |
|---|---|---:|---:|---:|---:|
| Save F64 | 2 × 4096 × 16 | 0.390 → 0.334 | 0.373 | 0.396 → 0.328 | 0.383 |
| Load F64 | 2 × 4096 × 16 | 0.209 → 0.199 | 0.128 | 0.181 → 0.202 | 0.206 |
| Single F64 | 2 × 4096 × 16 | 0.098 → 0.097 | 0.083 | 0.093 → 0.092 | 0.120 |
| Save F64 | 2 × 1024 × 1024 | 4.054 → 2.917 | 2.888 | 3.988 → 2.939 | 3.023 |
| Load F64 | 2 × 1024 × 1024 | 1.979 → 1.893 | 1.319 | 1.881 → 0.926 | 0.764 |
| Single F64 | 2 × 1024 × 1024 | 0.715 → 0.750 | 0.609 | 0.818 → 0.483 | 0.416 |
| Save F64 | 32 × 256 × 256 | 3.893 → 3.508 | 4.168 | 3.894 → 3.455 | 4.729 |
| Load F64 | 32 × 256 × 256 | 1.732 → 1.734 | 1.545 | 1.859 → 1.256 | 2.153 |
| Single F64 | 32 × 256 × 256 | 0.089 → 0.091 | 0.113 | 0.104 → 0.098 | 0.158 |
| Save BF16 | 1 × 4096 × 4096 | 7.430 → 7.830 | 6.385 | 12.154 → 10.617 | 14.991 |
| Load BF16 | 1 × 4096 × 4096 | 4.478 → 4.549 | 2.912 | 4.433 → 2.393 | 1.483 |
| Save F32 | 1 × 2048 × 4096 | 7.563 → 7.375 | 5.903 | 15.462 → 9.767 | 16.106 |
| Load F32 | 1 × 2048 × 4096 | 5.380 → 5.361 | 2.915 | 5.422 → 2.687 | 1.487 |
| AdamW | 1 × 4096 × 16 | 0.246 → 0.241 | 0.135 | 0.180 → 0.182 | 0.203 |
| AdamW | 1 × 1024 × 1024 | 2.325 → 2.313 | 1.270 | 2.170 → 1.225 | 0.752 |
| AdamW | 16 × 256 × 256 | 2.288 → 2.219 | 1.550 | 1.981 → 1.282 | 2.061 |

Eight-worker reads of two 1024 × 1024 FP64 tensors improved 2.03×.
The corresponding AdamW restore improved 1.77×. Save allocations for
that payload fell from 263,376 to 1,232 bytes. GoAI led in 14 of 32
comparisons with Python. Single-worker BF16 saves took 5% longer
than prior GoAI. The small eight-worker FP64 load below the parallel
threshold also rose from 0.181 to 0.202 ms. Write timings varied
considerably across trials.

Build with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/io-after ./format/safetensors`
and `CGO_ENABLED=0 go test -c -o /tmp/nn-after ./nn`. Repeat for the
two before binaries on `4b1790911` with
`format/safetensors/checkpoint_bench_test.go` added. Run twice from
the repository root with
`python3 internal/benchcompare/checkpoint_io_compare.py /tmp/io-before /tmp/io-after /tmp/nn-before /tmp/nn-after`.
The [raw timings](../internal/benchcompare/leadership/evidence/m2-checkpoint-io-20270101/timings.csv)
combine both runs, each with eight alternating rounds and three timed
operations per trial.

## Optimizer checkpoints on Apple M2 Pro, 2027-01-01

Index reconstruction and offset calculations took 41% of CPU samples
when restoring two 1024 × 1024 AdamW moments. SGD, Adam and AdamW, Lion,
Muon and Adafactor now validate the entire state map before copying
directly into private buffers. Large tensors split across workers.
For many smaller tensors the workers split the list of copies instead.
Snapshots retain independent storage with one fewer full copy.

Median milliseconds per AdamW checkpoint operation, previous GoAI → new
GoAI. Shape is parameter count × rows × columns. Snapshot copies both
FP64 moments and scalars. Restore uses contiguous FP64 inputs, BF16
widens the moments, transpose reads FP64 views, and file includes reading
and restoring a warm-cache FP64 safetensors file.

Torch shows PyTorch 2.12.1 tensor operations on the same buffers.
Snapshots use clone. Restore columns show the faster median of `copy_`
and foreach copies into preallocated FP64 buffers. File uses safetensors
0.8.0 with the same keys and values. These controls omit optimizer
validation and measure independent copies. An operation that only
returns references to existing state would do less work.

| Operation | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---:|---:|---:|---:|
| Snapshot | 1 × 4096 × 16 | 0.179 → 0.105 | 0.024 | 0.176 → 0.111 | 0.066 |
| Restore | 1 × 4096 × 16 | 0.605 → 0.022 | 0.022 | 0.628 → 0.023 | 0.062 |
| BF16 | 1 × 4096 × 16 | 0.649 → 0.026 | 0.019 | 0.648 → 0.029 | 0.063 |
| Transpose | 1 × 4096 × 16 | 0.627 → 0.064 | 0.083 | 0.610 → 0.065 | 0.084 |
| File | 1 × 4096 × 16 | 0.775 → 0.197 | 0.122 | 0.745 → 0.169 | 0.173 |
| Snapshot | 1 × 1024 × 1024 | 1.617 → 0.969 | 0.425 | 1.725 → 0.967 | 0.116 |
| Restore | 1 × 1024 × 1024 | 9.358 → 0.413 | 0.394 | 9.291 → 0.261 | 0.107 |
| BF16 | 1 × 1024 × 1024 | 9.778 → 0.481 | 0.305 | 9.868 → 0.207 | 0.092 |
| Transpose | 1 × 1024 × 1024 | 9.956 → 2.070 | 1.941 | 9.966 → 0.400 | 2.052 |
| File | 1 × 1024 × 1024 | 10.858 → 2.196 | 1.243 | 10.928 → 2.140 | 0.610 |
| Snapshot | 16 × 256 × 256 | 1.486 → 1.024 | 0.483 | 1.607 → 0.903 | 1.133 |
| Restore | 16 × 256 × 256 | 9.331 → 0.410 | 0.432 | 9.376 → 0.233 | 1.002 |
| BF16 | 16 × 256 × 256 | 9.788 → 0.478 | 0.320 | 9.903 → 0.157 | 0.985 |
| Transpose | 16 × 256 × 256 | 9.606 → 1.352 | 1.530 | 9.725 → 0.278 | 1.604 |
| File | 16 × 256 × 256 | 10.730 → 2.083 | 1.482 | 10.968 → 1.975 | 1.808 |

On eight workers, restoring one 1024 × 1024 matrix from memory fell
from 9.29 to 0.26 ms, with allocation falling from 16 MiB to 605 bytes.
Snapshot and file restore allocations each fell from 32 to 16 MiB.
Restoring sixteen BF16 matrices improved 62.95× over prior GoAI and
6.26× over the faster Torch copy. Torch remained faster in 18 of 30
comparisons, including the 1024 × 1024 file load. These timings do not
measure cold storage or model weight loading.

Use Go 1.27.5 with `CGO_ENABLED=0 go test -c -o /tmp/after ./nn` and
repeat for `/tmp/before` on `8e03e098e` with
`nn/optim_state_bench_test.go` added. Run
`python3 internal/benchcompare/optim_state_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-optim-state-20270101/timings.csv)
cover eight rounds alternating execution order and six timed operations
per trial. Resume tests use varying gradients and compare the resumed
trajectory with uninterrupted training.

## Wide Muon products on Apple M2 Pro, 2027-01-01

Newton-Schulz took 81% of CPU samples on a 128 × 1024 BF16 projection.
The Gram matrix and its square are symmetric. On supported M2 processors,
Muon now packs each input once and computes the lower triangle in 32 × 32
blocks, mirroring blocks across the diagonal. Each dot product retains its
original FP64 accumulation order. Above 512 rows on the shorter axis,
workers pair long and short rows of blocks and reuse the polynomial
matrix storage for disjoint panels of the final product.

Median milliseconds per update, previous GoAI → new GoAI. T marks a
transposed gradient. Torch columns show a matching FP64 recurrence /
native PyTorch 2.12.1 Muon with BF16 Newton-Schulz iterations. The
first five shapes are controls outside the new dispatch.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.612 → 0.614 | 0.704 / 4.093 | 0.659 → 0.644 | 1.153 / 4.350 |
| BF16 | BF16 | 16 × 4096 | 0.537 → 0.534 | 0.708 / 4.424 | 0.540 → 0.541 | 1.141 / 5.014 |
| F16 | F16 | 4096 × 16 | 0.646 → 0.641 | 0.703 / 3.835 | 0.643 → 0.650 | 1.082 / 4.283 |
| F32 | F32 | 16 × 4096 T | 0.549 → 0.547 | 0.723 / 3.809 | 0.549 → 0.555 | 1.110 / 4.220 |
| F64 | F64 | 31 × 513 | 0.516 → 0.517 | 0.315 / 0.897 | 0.520 → 0.530 | 0.319 / 1.014 |
| F32 | F32 | 128 × 128 | 0.605 → 0.371 | 0.332 / 7.144 | 0.639 → 0.378 | 0.340 / 6.947 |
| BF16 | BF16 | 128 × 1024 | 2.764 → 1.754 | 1.485 / 56.788 | 3.442 → 1.791 | 1.868 / 54.021 |
| F32 | F32 | 1024 × 128 | 3.198 → 1.927 | 1.633 / 48.134 | 4.095 → 1.928 | 1.921 / 44.964 |
| F32 | F32 | 256 × 256 | 2.834 → 1.849 | 1.954 / 59.102 | 2.900 → 1.862 | 2.583 / 56.116 |
| F32 | F32 | 64 × 512 | 0.969 → 0.364 | 0.330 / 4.339 | 0.958 → 0.374 | 0.338 / 4.233 |
| F32 | F32 | 256 × 1024 | 8.002 → 5.108 | 4.741 / 252.309 | 9.652 → 5.251 | 4.671 / 235.445 |
| F32 | F32 | 512 × 512 | 16.806 → 10.994 | 9.495 / 863.850 | 14.929 → 11.283 | 9.866 / 837.691 |
| F32 | F32 | 1024 × 1024 | 107.502 → 83.709 | 64.085 / 7037.669 | 71.978 → 60.876 | 65.371 / 6816.763 |

All 16 targeted medians improved by 1.18–2.66× over prior GoAI.
Eight-worker 1024 × 1024 updates reached 60.88 ms versus 65.37 ms for
FP64 Torch. Native Torch was substantially slower on this CPU. The FP64
Torch control won 12 of the 16 targeted cases. The other ten control
medians moved by less than 3% in either direction. These measurements
cover optimizer steps with fixed gradients.

All 13 parameter buffers matched prior GoAI byte for byte after seven
updates. Tests check ordered dot products, unaligned block strides,
uneven triangular work distribution and replay before any input
mutation on NaN results.

Use Go 1.27.5 with `CGO_ENABLED=0 go test -c -o /tmp/after ./nn` and
repeat for `/tmp/before` on `fe47cdcbac` with the expanded
`nn/muon_precision_bench_test.go`. Run
`python3 internal/benchcompare/muon_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-muon-wide-20270101/timings.csv)
cover eight alternating rounds of six updates after warmup, five
Newton-Schulz iterations, learning rate 0.02 and weight decay 0.01.

## Rank-16 Muon on Apple M2 Pro, 2027-01-01

Newton-Schulz took 87% of sampled CPU time on a 16 × 4096 BF16
adapter. Muon now shares the CPU backend's FP64 transpose routine.
On supported physical M2 machines, AMX forms the Gram matrix directly
from the packed transpose and reads 32 adjacent projection columns
at a time for the second large product. The update reuses the Gram
buffer to pack the polynomial matrix. NEON checks the product for
NaNs before updating any weights so the backend can replay it if needed.
Unaligned panels retain the ordinary product path.

Median milliseconds per update, previous GoAI → new GoAI. T marks a
transposed gradient. Torch columns show a matching FP64 recurrence /
native PyTorch 2.12.1 Muon with BF16 Newton-Schulz iterations. The
five shapes after the rank-16 rows are controls.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 1.452 → 0.599 | 0.687 / 3.902 | 1.443 → 0.627 | 1.105 / 4.523 |
| BF16 | BF16 | 16 × 4096 | 1.186 → 0.504 | 0.686 / 4.113 | 1.163 → 0.522 | 1.120 / 4.844 |
| F16 | F16 | 4096 × 16 | 1.466 → 0.608 | 0.683 / 3.767 | 1.445 → 0.625 | 1.085 / 4.528 |
| F32 | F32 | 16 × 4096 T | 1.187 → 0.516 | 0.699 / 3.786 | 1.188 → 0.538 | 1.114 / 4.354 |
| F64 | F64 | 31 × 513 | 0.508 → 0.498 | 0.300 / 0.875 | 0.518 → 0.519 | 0.302 / 0.981 |
| F32 | F32 | 128 × 128 | 0.603 → 0.611 | 0.337 / 7.047 | 0.643 → 0.623 | 0.335 / 6.697 |
| BF16 | BF16 | 128 × 1024 | 2.740 → 2.735 | 1.451 / 55.688 | 3.676 → 3.404 | 1.867 / 53.147 |
| F32 | F32 | 1024 × 128 | 3.230 → 3.182 | 1.599 / 47.540 | 3.765 → 3.744 | 1.901 / 44.717 |
| F32 | F32 | 256 × 256 | 2.790 → 2.760 | 1.933 / 58.869 | 2.926 → 2.728 | 2.571 / 54.898 |

Rank-16 updates improved 2.21–2.42× over prior GoAI. Against the faster
FP64 Torch control, speedups reached 1.12–1.36× on one worker and
1.73–2.15× on eight. FP64 Torch won all ten comparisons on other shapes.
These CPU measurements cover only the optimizer update.

All nine parameter buffers matched prior GoAI byte for byte after seven
updates. Independent tests compare both orientations against ordered
FP64 dot products, including incomplete panels and fallback sizes.

Build `10c07c3bf` and this revision with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/before ./nn` and
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` respectively. Run
`python3 internal/benchcompare/muon_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-muon-amx-20270101/timings.csv)
cover eight alternating rounds of six updates after warmup, five
Newton-Schulz iterations, learning rate 0.02 and weight decay 0.01.

## Muon workspace on Apple M2 Pro, 2027-01-01

Muon now reuses the search direction buffer for the transpose, matrix
product and final tall output. The polynomial update overwrites the
squared Gram matrix once its last consumer reads it. For an R × C matrix
with short axis S, momentum and workspace now occupy 3RC + 2S² FP64
values. Each parameter retains independent storage. Mixed gradients are
read in tiles and strided gradients no longer need a full contiguous copy.

On supported Apple processors the backend can pack aligned Gram products
from a transpose view. Small irregular panels also benefited from a view.
Long, narrow reductions kept the blocked transpose because packing the
view added temporary allocations.

Median milliseconds per warmed update. GoAI columns show previous → new.
Torch columns show an FP64 recurrence matching GoAI / native
`torch.optim.Muon` in PyTorch 2.12.1. Native Muon uses BF16 for the
Newton-Schulz iteration and clamps the norm to epsilon. GoAI and the FP64
control add epsilon to the norm. T marks a transposed gradient.
Constructor allocation in MiB is the eight-worker Go benchmark median.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 | Constructor MiB |
|---|---|---|---:|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 1.927 → 1.519 | 0.723 / 3.935 | 1.945 → 1.465 | 1.189 / 4.659 | 3.008 → 1.505 |
| BF16 | BF16 | 16 × 4096 | 2.059 → 1.232 | 0.722 / 4.376 | 2.053 → 1.181 | 1.189 / 5.294 | 2.507 → 1.505 |
| F16 | F16 | 4096 × 16 | 2.415 → 1.523 | 0.715 / 3.938 | 2.516 → 1.527 | 1.192 / 4.758 | 3.008 → 1.505 |
| F32 | F32 | 16 × 4096 T | 1.392 → 1.246 | 0.735 / 3.842 | 1.496 → 1.333 | 1.225 / 5.297 | 2.507 → 1.505 |
| F64 | F64 | 31 × 513 | 0.621 → 0.523 | 0.318 / 0.915 | 0.657 → 0.534 | 0.334 / 1.042 | 0.650 → 0.392 |
| F32 | F32 | 128 × 128 | 0.679 → 0.623 | 0.340 / 7.378 | 0.723 → 0.660 | 0.353 / 7.136 | 1.002 → 0.626 |
| BF16 | BF16 | 128 × 1024 | 4.903 → 2.843 | 1.510 / 58.652 | 5.438 → 3.704 | 2.118 / 55.279 | 5.377 → 3.251 |
| F32 | F32 | 1024 × 128 | 4.257 → 3.321 | 1.679 / 49.787 | 4.724 → 3.859 | 2.280 / 47.671 | 6.377 → 3.251 |
| F32 | F32 | 256 × 256 | 3.864 → 2.885 | 1.987 / 62.040 | 3.641 → 2.777 | 2.907 / 57.874 | 4.002 → 2.501 |

All 18 step medians improved over previous GoAI by 1.09–1.74×.
On one worker, the 256 × 256 case ran 21.50× faster than native
PyTorch Muon. The FP64 Torch control was faster in 16 of 18 cases.
These measurements cover CPU updates alone. The native BF16 result is
specific to this processor and software stack.

At eight workers the transposed 16 × 4096 gradient fell from 265,616
to 3,248 allocated bytes per step. The 31 × 513 case traded higher
temporary panel allocations (3,248 → 24,725 bytes per step) for lower
latency (0.657 → 0.534 ms) and lower constructor allocation.

After seven updates all nine GoAI parameter buffers matched the
previous version byte for byte. Maximum absolute differences against
the FP64 control were 0.00048828125 for FP16, below 2e-16 for FP64
and zero for FP32 and BF16. Native Torch differed by up to 0.013671875.

Build Go 1.27.5 binaries with
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` and repeat for
`/tmp/before` on `bc92446c5` with `nn/muon_precision_bench_test.go`
added. Run
`python3 internal/benchcompare/muon_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-muon-20270101/timings.csv)
cover eight alternating rounds of six updates after warmup, five
Newton-Schulz iterations, learning rate 0.02 and weight decay 0.01.

## Mixed SAM on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes took 75% of CPU samples in a BF16 SAM
update with AdamW. The new implementation carries the same FP64 sum of
squares across gradient tiles in parameter order. Independent workers
apply and restore perturbations. ARM64 vector instructions save the
rounded perturbation separately from the fused ascent calculation.
Strided parameters and overlapping inputs retain scalar ascent.

These CPU benchmarks use fixed gradients for both calls, excluding both
model evaluations. SAM measures the global norm, ascent and restore.
+AdamW also includes the base optimizer. T marks a transposed gradient.
Median milliseconds per update, previous GoAI → tiled Go → final.
PyTorch 2.12.1 uses eager SAM operations and fused AdamW with FP64 /
parameter-precision state. A transposed gradient is copied to the
parameter layout inside the timed AdamW case. GoAI keeps FP64 state.

| Work | Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---|---:|---:|---:|---:|
| SAM | F32 | BF16 | 4096 × 16 | 0.892 → 0.131 → 0.102 | 0.116 / 0.050 | 0.888 → 0.130 → 0.102 | 0.314 / 0.153 |
| SAM | F32 | F16 | 1024 × 1024 | 14.434 → 2.150 → 1.684 | 1.845 / 0.730 | 14.381 → 1.433 → 1.381 | 1.103 / 0.505 |
| SAM | F32 | BF16 | 1024 × 1024 | 14.459 → 2.053 → 1.586 | 1.841 / 0.727 | 14.416 → 1.343 → 1.339 | 1.081 / 0.511 |
| SAM | F16 | F16 | 1024 × 1024 | 24.878 → 2.636 → 2.137 | 1.821 / 1.392 | 24.868 → 1.455 → 1.322 | 1.087 / 0.346 |
| SAM | BF16 | BF16 | 1024 × 1024 | 23.528 → 2.554 → 2.046 | 2.454 / 1.107 | 23.525 → 1.420 → 1.289 | 1.116 / 0.520 |
| SAM | BF16 | F32 | 1024 × 1024 | 19.469 → 2.426 → 1.933 | 2.482 / 1.333 | 19.443 → 1.308 → 1.221 | 1.245 / 0.607 |
| SAM | F64 | BF16 | 1024 × 1024 | 14.983 → 2.306 → 1.947 | 1.319 / 1.315 | 14.912 → 1.550 → 1.585 | 0.822 / 0.816 |
| SAM | F32 | F32 | 1024 × 1024 | 2.689 → 1.953 → 1.455 | 1.887 / 0.576 | 2.898 → 1.337 → 1.267 | 1.197 / 0.413 |
| SAM | F32 | F32 | 512 × 512 T | 3.247 → 0.763 → 0.659 | 0.586 / 0.290 | 3.195 → 0.586 → 0.565 | 0.504 / 0.210 |
| SAM | F32 | BF16 | 512 × 512 T | 3.612 → 0.806 → 0.701 | 0.586 / 0.310 | 3.587 → 0.586 → 0.569 | 0.506 / 0.243 |
| +AdamW | F32 | BF16 | 4096 × 16 | 0.977 → 0.200 → 0.172 | 0.216 / 0.099 | 0.944 → 0.181 → 0.153 | 0.464 / 0.227 |
| +AdamW | F32 | F16 | 1024 × 1024 | 15.699 → 3.394 → 2.977 | 3.195 / 1.246 | 14.619 → 1.629 → 1.625 | 1.581 / 0.658 |
| +AdamW | F32 | BF16 | 1024 × 1024 | 15.689 → 3.260 → 2.843 | 3.199 / 1.254 | 14.660 → 1.584 → 1.591 | 1.574 / 0.658 |
| +AdamW | F16 | F16 | 1024 × 1024 | 26.276 → 4.025 → 3.583 | 3.146 / 1.994 | 24.991 → 1.717 → 1.647 | 1.524 / 0.495 |
| +AdamW | BF16 | BF16 | 1024 × 1024 | 25.020 → 4.002 → 3.554 | 4.077 / 2.002 | 23.667 → 1.680 → 1.610 | 1.640 / 0.699 |
| +AdamW | BF16 | F32 | 1024 × 1024 | 20.836 → 3.793 → 3.371 | 4.100 / 2.235 | 19.621 → 1.589 → 1.527 | 1.688 / 0.763 |
| +AdamW | F64 | BF16 | 1024 × 1024 | 16.147 → 3.442 → 3.214 | 2.377 / 2.373 | 15.175 → 1.806 → 1.794 | 1.158 / 1.166 |
| +AdamW | F32 | F32 | 1024 × 1024 | 4.037 → 3.045 → 2.632 | 3.216 / 1.095 | 3.254 → 1.627 → 1.563 | 1.640 / 0.557 |
| +AdamW | F32 | F32 | 512 × 512 T | 3.763 → 1.206 → 1.099 | 0.915 / 0.382 | 3.344 → 0.719 → 0.697 | 0.701 / 0.395 |
| +AdamW | F32 | BF16 | 512 × 512 T | 4.068 → 1.278 → 1.171 | 0.917 / 0.461 | 3.718 → 0.740 → 0.708 | 0.696 / 0.335 |

On eight workers, SAM with AdamW improved 15.18× for FP16 and 14.70×
for BF16 against prior GoAI. The 4096 × 16 adapter beat the faster
Torch control by 1.49× with AdamW and 1.50× without it. The faster
Torch control won the remaining 38 comparisons. All twenty final
parameter buffers matched prior GoAI byte for byte after seven updates.
Maximum absolute differences were below 4e-16 against the FP64 control
and at most 0.0078125 against native state. Separate tests check the
weights observed during the second callback against a scalar oracle.

Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/after ./nn`.
For `/tmp/before`, use `101f2be03` plus the new
`nn/optim_mixed_bench_test.go`. For `/tmp/tiled`, use a Go overlay
replacing `nn/sam_arm64.go` with the body of `nn/sam_other.go` without
its build constraint and excluding `nn/sam_arm64.s`. Run
`python3 internal/benchcompare/sam_compare.py /tmp/before /tmp/tiled /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-sam-20270101/timings.csv)
cover eight alternating rounds with six measured iterations after warmup,
radius 0.05, learning rate 1/1024 and weight decay 0.01.

## Lookahead on Apple M2 Pro, 2027-01-01

Profiling a BF16 Lookahead cycle exposed repeated tensor indexing during
synchronization. Workers now capture or update contiguous slow weights in
independent ranges. Half weights use bounded FP32 conversion tiles and
FP64 interpolation. NEON widens FP32 values and synchronizes eight weights
at once. Parallel FP32 and FP64 synchronization kept the scalar inner
loop because it was faster than vectorizing each worker's range.

Median milliseconds. Capture includes GoAI construction or a PyTorch
slow-weight copy. Sync measures interpolation and reset with an empty
GoAI base optimizer. Cycle includes five AdamW steps and one sync with
alpha 0.5. Weights and gradients share the indicated type except for
the rank-16 adapter, which uses FP32 weights and BF16 gradients.

GoAI columns show previous → tiled Go → final. Torch columns show
PyTorch 2.12.1 with FP64 / parameter-precision state. Both use fused
AdamW and in-place linear interpolation. The FP64 control rounds fast
weights back to storage precision after each step, as GoAI does.

| Work | Weights | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| Capture | F32 | 4096 × 16 | 0.289 → 0.052 → 0.044 | 0.010 / 0.007 | 0.286 → 0.054 → 0.046 | 0.034 / 0.034 |
| Capture | F16 | 1024 × 1024 | 5.001 → 0.797 → 0.618 | 0.153 / 0.043 | 4.961 → 0.424 → 0.413 | 0.062 / 0.053 |
| Capture | BF16 | 1024 × 1024 | 4.824 → 0.555 → 0.375 | 0.149 / 0.043 | 4.880 → 0.358 → 0.319 | 0.063 / 0.051 |
| Capture | F32 | 1024 × 1024 | 4.234 → 0.490 → 0.305 | 0.132 / 0.084 | 4.267 → 0.384 → 0.352 | 0.070 / 0.055 |
| Capture | F64 | 1024 × 1024 | 4.489 → 0.318 → 0.314 | 0.167 / 0.168 | 4.523 → 0.324 → 0.301 | 0.077 / 0.079 |
| Sync | F32 | 4096 × 16 | 0.039 → 0.033 → 0.016 | 0.035 / 0.016 | 0.040 → 0.033 → 0.017 | 0.114 / 0.071 |
| Sync | F16 | 1024 × 1024 | 9.012 → 0.775 → 0.509 | 0.554 / 0.187 | 9.016 → 0.171 → 0.139 | 0.242 / 0.134 |
| Sync | BF16 | 1024 × 1024 | 8.078 → 0.738 → 0.494 | 0.878 / 0.293 | 8.078 → 0.169 → 0.136 | 0.270 / 0.213 |
| Sync | F32 | 1024 × 1024 | 0.639 → 0.543 → 0.267 | 0.560 / 0.232 | 0.637 → 0.143 → 0.146 | 0.233 / 0.123 |
| Sync | F64 | 1024 × 1024 | 0.647 → 0.495 → 0.307 | 0.464 / 0.463 | 0.645 → 0.138 → 0.143 | 0.179 / 0.185 |
| Cycle | F32 | 4096 × 16 | 0.423 → 0.414 → 0.398 | 0.576 / 0.308 | 0.275 → 0.273 → 0.260 | 1.016 / 0.597 |
| Cycle | F16 | 1024 × 1024 | 16.474 → 8.149 → 7.908 | 8.132 / 3.290 | 10.882 → 1.527 → 1.470 | 2.840 / 0.878 |
| Cycle | BF16 | 1024 × 1024 | 15.483 → 8.170 → 7.932 | 9.946 / 4.907 | 9.953 → 1.529 → 1.497 | 2.963 / 1.143 |
| Cycle | F32 | 1024 × 1024 | 6.266 → 6.176 → 5.906 | 8.257 / 2.836 | 1.779 → 1.242 → 1.243 | 3.098 / 0.792 |
| Cycle | F64 | 1024 × 1024 | 5.739 → 5.583 → 5.396 | 5.691 / 5.692 | 2.003 → 1.417 → 1.443 | 1.583 / 1.599 |

Eight-worker FP16 synchronization improved 65.01× over prior GoAI.
The complete cycle improved 7.40× for FP16 and 6.65× for BF16.
All ten cycle medians beat the FP64 Torch control. Native Torch won
seven cycles and was faster at initial capture. The adapter cycle
ran 2.29× faster than native Torch with eight workers.

After seven cycles (35 AdamW steps) and in all isolated sync cases,
GoAI fast weights matched the previous version byte for byte. Maximum
absolute error against the FP64 Torch control was below 8e-16. Against
native state it reached 0.05176 for FP16 and 0.02735 for BF16. State
tests separately check unrounded slow weights with alpha 0.37.

Build Go 1.27.5 test binaries with
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn`. For `/tmp/before`, use
`0551fcc26` plus `nn/lookahead_bench_test.go`. For `/tmp/tiled`, use a
Go overlay replacing `nn/lookahead_arm64.go` with the body of
`nn/lookahead_other.go` without its build constraint and excluding
`nn/lookahead_arm64.s`. Run
`python3 internal/benchcompare/lookahead_compare.py /tmp/before /tmp/tiled /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-lookahead-20270101/timings.csv)
cover eight alternating rounds with six measured iterations after warmup,
learning rate 1/1024 and weight decay 0.01.

## ARM64 AdEMAMix on Apple M2 Pro, 2027-01-01

On one worker, the FP64 arithmetic loop accounted for 95% of CPU samples
with FP32 weights and BF16 gradients. The NEON kernel processes four
coordinates per iteration. Native FP32 and FP64 loops round the old
moment contribution first, while mixed loops round the gradient
contribution first. Separate instruction sequences preserve both orders.
If a weight result is NaN, scalar execution resumes before that group
writes any state.

Median milliseconds per warmed step, previous GoAI → new GoAI. T marks a
transposed gradient. Torch columns show eager PyTorch 2.12.1 with reusable
buffers and FP64 / native state. Native uses FP32 except for FP64 weights.
GoAI retains FP64 state.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.135 → 0.071 | 0.212 / 0.113 | 0.071 → 0.046 | 0.584 / 0.476 |
| F32 | F16 | 1024 × 1024 | 2.154 → 1.170 | 3.589 / 1.637 | 0.368 → 0.262 | 1.674 / 0.831 |
| F32 | BF16 | 1024 × 1024 | 2.165 → 1.104 | 3.594 / 1.655 | 0.361 → 0.252 | 1.679 / 0.831 |
| F16 | F16 | 1024 × 1024 | 2.411 → 1.328 | 3.580 / 1.935 | 0.394 → 0.263 | 1.640 / 0.966 |
| BF16 | BF16 | 1024 × 1024 | 2.421 → 1.334 | 3.886 / 2.030 | 0.391 → 0.268 | 1.687 / 0.987 |
| BF16 | F32 | 1024 × 1024 | 2.334 → 1.272 | 3.901 / 1.885 | 0.382 → 0.258 | 1.723 / 0.904 |
| F64 | BF16 | 1024 × 1024 | 2.238 → 1.435 | 3.320 / 3.338 | 0.379 → 0.309 | 1.512 / 1.517 |
| F32 | F32 | 1024 × 1024 | 2.487 → 1.026 | 3.597 / 1.521 | 0.405 → 0.264 | 1.713 / 0.748 |
| F32 | F32 | 512 × 512 T | 0.651 → 0.472 | 0.963 / 0.886 | 0.167 → 0.147 | 0.815 / 0.665 |
| F32 | BF16 | 512 × 512 T | 0.681 → 0.502 | 0.959 / 0.533 | 0.164 → 0.148 | 0.811 / 0.641 |

The one-worker speedup against prior GoAI ranged from 1.36× to 2.42×.
Against the faster Torch control, GoAI reached 1.06–2.31× on one worker
and 2.84–10.30× on eight. The 10.30× case was a rank-16 adapter.
These are CPU optimizer step measurements. They do not measure a fused
PyTorch optimizer or end-to-end training.

Build `30dbb2e92` and this revision with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/before ./nn` and
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` respectively. Run
`python3 internal/benchcompare/ademamix_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-ademamix-neon-20270101/timings.csv)
cover eight alternating rounds with one warmup, six timed steps, learning
rate 1/1024 and weight decay 0.01. All ten weight buffers matched the
previous GoAI byte for byte after seven steps. Maximum absolute error
against the FP64 Torch control was 3.34e-16 or less.

## Mixed AdEMAMix on Apple M2 Pro, 2027-01-01

Index reconstruction and offset calculations took 33% of CPU samples
in a 1024 × 1024 BF16 step. Workers now update fast and slow momentum,
variance and weights in one pass over bounded tiles. Transposed gradients
use the existing blocked gather. The native FP32 and FP64 loops remain
unchanged because their original ARM64 rounding can differ from the
scalar fallback by one bit in the slow momentum.

Median milliseconds per warmed step, previous GoAI → new GoAI. T marks a
transposed gradient. Torch columns show eager PyTorch 2.12.1 with reusable
buffers and FP64 / native state. Native uses FP32 except for FP64 weights.
GoAI retains FP64 state.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.806 → 0.134 | 0.214 / 0.115 | 0.821 → 0.071 | 0.597 / 0.479 |
| F32 | F16 | 1024 × 1024 | 12.304 → 2.248 | 3.641 / 1.670 | 12.274 → 0.371 | 1.761 / 0.863 |
| F32 | BF16 | 1024 × 1024 | 12.878 → 2.167 | 3.636 / 1.670 | 13.071 → 0.361 | 1.729 / 0.908 |
| F16 | F16 | 1024 × 1024 | 15.646 → 2.406 | 3.626 / 1.945 | 15.851 → 0.391 | 1.713 / 1.037 |
| BF16 | BF16 | 1024 × 1024 | 15.184 → 2.402 | 3.943 / 2.045 | 15.279 → 0.391 | 1.738 / 1.022 |
| BF16 | F32 | 1024 × 1024 | 14.205 → 2.317 | 3.954 / 1.912 | 14.254 → 0.380 | 1.763 / 0.940 |
| F64 | BF16 | 1024 × 1024 | 13.005 → 2.236 | 3.363 / 3.360 | 13.135 → 0.380 | 1.572 / 1.558 |
| F32 | F32 | 1024 × 1024 | 2.486 → 2.481 | 3.645 / 1.529 | 0.489 → 0.408 | 1.761 / 0.788 |
| F32 | F32 | 512 × 512 T | 3.152 → 0.650 | 0.985 / 0.898 | 3.083 → 0.171 | 0.866 / 0.666 |
| F32 | BF16 | 512 × 512 T | 3.288 → 0.680 | 0.985 / 0.539 | 3.322 → 0.162 | 0.837 / 0.644 |

On eight workers, FP16 improved 40.54× over prior GoAI and beat the
faster Torch control by 2.65×. The rank-16 adapter beat that control by
6.78×. On one worker, the native FP32 state control won eight cases.
The unchanged dense FP32 timing shows run variation. These results cover
CPU optimizer steps only. Fused implementations and full training runs
require separate measurements.

Build pure Go test binaries with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` and repeat for
`/tmp/before` with `nn/ademamix.go` and `nn/optim_mixed.go` from
`070153241`, keeping the new benchmark. Run
`python3 internal/benchcompare/ademamix_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-ademamix-20270101/timings.csv)
cover eight alternating rounds with one warmup, six timed steps, learning
rate 1/1024 and weight decay 0.01. All ten weight buffers matched the
previous GoAI byte for byte after seven steps. Maximum absolute error
against the FP64 Torch control was 3.34e-16 or less.

## Mixed D-Adaptation on Apple M2 Pro, 2027-01-01

Index reconstruction and offset calculations took a third of the sampled
time in a 1024 × 1024 BF16 D-Adapted Adam step. The new implementation
widens half precision inputs in tiles and gathers transposed gradients
by row. Both distance sums retain their previous order across tiles and
parameters. Contiguous FP32 and FP64 gradients keep the existing parallel
partition. Once the global estimate is available, workers can update
contiguous weights independently.

Median milliseconds per warmed optimizer step, previous GoAI → new GoAI.
T marks a transposed gradient. Torch columns show eager PyTorch 2.12.1
using reusable buffers with FP64 / native state. Native uses FP32 except
for FP64 weights. GoAI keeps FP64 state throughout.

| Weight | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.468 → 0.159 | 0.272 / 0.148 | 0.460 → 0.156 | 0.797 / 0.651 |
| F32 | F16 | 1024 × 1024 | 7.348 → 2.598 | 4.515 / 2.141 | 6.422 → 1.828 | 2.303 / 1.199 |
| F32 | BF16 | 1024 × 1024 | 7.389 → 2.533 | 4.509 / 2.139 | 6.478 → 1.780 | 2.346 / 1.198 |
| F16 | F16 | 1024 × 1024 | 15.245 → 2.755 | 4.514 / 2.418 | 15.071 → 1.821 | 2.321 / 1.341 |
| BF16 | BF16 | 1024 × 1024 | 14.374 → 2.709 | 4.830 / 2.522 | 14.277 → 1.757 | 2.304 / 1.351 |
| BF16 | F32 | 1024 × 1024 | 9.890 → 2.651 | 4.823 / 2.384 | 8.586 → 0.610 | 2.298 / 1.285 |
| F64 | BF16 | 1024 × 1024 | 7.407 → 2.498 | 4.246 / 4.249 | 6.563 → 1.847 | 2.099 / 2.095 |
| F32 | F32 | 1024 × 1024 | 2.934 → 2.465 | 4.536 / 1.999 | 0.666 → 0.502 | 2.280 / 1.124 |
| F32 | F32 | 512 × 512 T | 1.721 → 0.763 | 1.221 / 1.159 | 1.668 → 0.745 | 1.092 / 0.895 |
| F32 | BF16 | 512 × 512 T | 1.893 → 0.766 | 1.218 / 0.653 | 1.759 → 0.718 | 1.069 / 0.855 |

With eight workers, BF16 weights and FP32 gradients improved 14.08× over
GoAI and ran 2.11× faster than the faster Torch control. Dense half
gradients still lost to native FP32 state on the large FP32 and half
weight cases. These measurements cover an eager CPU recurrence. They
do not establish a speedup against fused kernels or full training runs.

Build pure Go test binaries with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/after ./nn` and repeat for
`/tmp/before` with `nn/dadaptation.go` from `1bb78efe5`, retaining
the new benchmark. Run
`python3 internal/benchcompare/dadapt_compare.py /tmp/before /tmp/after`
from the repository root. The [raw timings](../internal/benchcompare/leadership/evidence/m2-dadapt-20270101/timings.csv)
cover eight rounds alternating execution order, one warmup and six timed
steps per trial with initial distance 1/1024 and weight decay 0.01.
After seven steps all ten GoAI parameter buffers matched the previous
implementation byte for byte. Maximum absolute differences from the
FP64 Torch control were 0.00390625 for FP16, zero for BF16, 4.77e-7
for FP32 and 6.16e-11 for FP64 weights.

## ARM64 Cautious AdamW on Apple M2 Pro, 2027-01-01

The direction and mask pass accounted for 85% of samples on one worker
with FP32 parameters and BF16 gradients. The new NEON kernel computes
four FP64 directions at a time and counts the lanes whose direction
times gradient is positive. Testing the product preserves the original
mask even when it underflows. After combining counts, a second kernel
updates eight weights at a time, keeping decay outside the mask. Groups
with NaNs return to the scalar loop before any output is written.

Median milliseconds per warmed step. Each GoAI column shows previous →
new. T indicates a transposed gradient. Torch gives the faster median
of two eager PyTorch 2.12.1 controls using FP64 or reduced precision
optimizer state. GoAI retains FP64 state.

| Parameter | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.198 → 0.079 | 0.166 | 0.111 → 0.061 | 0.578 |
| F32 | F16 | 1024 × 1024 | 3.277 → 1.374 | 2.419 | 0.531 → 0.381 | 1.076 |
| F32 | BF16 | 1024 × 1024 | 3.257 → 1.303 | 2.421 | 0.522 → 0.352 | 1.094 |
| F16 | F16 | 1024 × 1024 | 3.395 → 1.553 | 2.694 | 0.540 → 0.351 | 1.232 |
| BF16 | BF16 | 1024 × 1024 | 3.382 → 1.527 | 2.797 | 0.539 → 0.347 | 1.245 |
| BF16 | F32 | 1024 × 1024 | 3.313 → 1.442 | 2.664 | 0.532 → 0.355 | 1.190 |
| F64 | BF16 | 1024 × 1024 | 3.211 → 1.306 | 4.135 | 0.553 → 0.364 | 1.701 |
| F32 | F32 | 1024 × 1024 | 3.189 → 1.224 | 2.286 | 0.517 → 0.368 | 1.015 |
| F32 | F32 | 512 × 512 T | 0.931 → 0.460 | 1.101 | 0.251 → 0.181 | 0.781 |
| F32 | BF16 | 512 × 512 T | 0.931 → 0.466 | 0.735 | 0.244 → 0.173 | 0.772 |

GoAI led the faster control in all 20 cases by 1.57–9.55×. The
eight-worker adapter reached 11.65× over the FP64 control. No dedicated
fused Cautious AdamW implementation was measured. Relative to the
previous GoAI build, throughput improved 2.00–2.61× on one worker
and 1.33–1.83× on eight.

All ten parameter tensors matched baseline bitwise after seven updates.
Direct tests check both input widths, offset buffers, partial groups,
underflow and NaN replay. Repeat the [mixed Cautious AdamW procedure](#mixed-cautious-adamw-on-apple-m2-pro-2027-01-01)
with complete baseline `41bdc5f57` and this revision.
[Raw timings and allocations for both controls](../internal/benchcompare/leadership/evidence/m2-cautious-neon-20270101/timings.csv)

## Mixed Cautious AdamW on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes accounted for 54% of sampled time in the
BF16 optimizer step. Workers now gather gradient tiles, update FP64
moments and count retained coordinates while writing the masked direction.
Summing those integer counts removes a separate scan. Weight decay
still applies outside the mask. All gradient reads finish before the
parameter changes, including when a gradient aliases the parameter.

Median milliseconds per warmed optimizer step on eight workers. T
indicates a transposed gradient. Eager PyTorch 2.12.1 uses the same
equations and reusable buffers. The first control matches GoAI's FP64
state. The second uses FP32 state except with F64 parameters.

| Parameter | Gradient | Shape | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---:|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.576 | 0.107 | 5.37× | 0.764 | 0.653 |
| F32 | F16 | 1024 × 1024 | 8.488 | 0.724 | 11.73× | 2.177 | 1.237 |
| F32 | BF16 | 1024 × 1024 | 8.264 | 0.713 | 11.59× | 2.198 | 1.271 |
| F16 | F16 | 1024 × 1024 | 17.147 | 0.740 | 23.18× | 2.169 | 1.432 |
| BF16 | BF16 | 1024 × 1024 | 15.945 | 0.736 | 21.66× | 2.235 | 1.439 |
| BF16 | F32 | 1024 × 1024 | 9.349 | 0.720 | 12.99× | 2.310 | 1.341 |
| F64 | BF16 | 1024 × 1024 | 8.319 | 0.720 | 11.55× | 2.004 | 2.063 |
| F32 | F32 | 1024 × 1024 | 1.434 | 0.699 | 2.05× | 2.244 | 1.204 |
| F32 | F32 | 512 × 512 T | 3.246 | 0.286 | 11.34× | 0.933 | 0.855 |
| F32 | BF16 | 512 × 512 T | 3.496 | 0.288 | 12.15× | 0.929 | 0.783 |

GoAI led the FP64 control in all 20 configurations. Against the faster
PyTorch control it led all ten eight-worker cases and two one-worker
cases, reaching 6.08× on the narrow adapter. These comparisons include
storage conversion and use eager tensor operations. No fused third-party
Cautious AdamW kernel was measured. On eight workers the adapter's
dispatch allocations rose from 192 to 384 bytes per step. Dense F32
allocations fell from 448 to 400 bytes.

All ten parameter tensors matched baseline bitwise after seven updates.
Maximum absolute differences were below 0.000489 against the FP64 control
and 0.00586 against the lower precision control. Tests compare both
moments and the scaled direction, including zero and single-coordinate
masks, offset views, shifted overlapping storage and transposed gradients.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`4c56bb2c0` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/cautious_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup, alternating two gradients.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-cautious-20270101/timings.csv)

## Mixed LAMB on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes accounted for 54% of sampled time in the
BF16 optimizer step. Mixed inputs now use bounded conversion tiles.
Large mixed layers compute independent moments and update directions in
parallel, then accumulate both norms in their original element order.
Splitting those two sums across workers slowed transposed cases in a
pilot. Dense F32 and F64 pairs compute both norms in the direction pass
with their existing worker partitions. All gradient reads finish before
the layer's weights change.

Median milliseconds per warmed optimizer step on eight workers. T
indicates a transposed gradient. Eager PyTorch 2.12.1 uses the same
equations and reusable buffers. The first control matches GoAI's FP64
state. The second uses FP32 except for F64 parameters.

| Parameter | Gradient | Shape | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---:|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 1.045 | 0.144 | 7.27× | 0.676 | 0.495 |
| F32 | F16 | 1024 × 1024 | 16.719 | 2.124 | 7.87× | 3.535 | 1.833 |
| F32 | BF16 | 1024 × 1024 | 16.689 | 2.007 | 8.32× | 3.464 | 1.799 |
| F16 | F16 | 1024 × 1024 | 19.926 | 2.071 | 9.62× | 3.286 | 2.132 |
| BF16 | BF16 | 1024 × 1024 | 19.483 | 1.955 | 9.97× | 3.447 | 2.122 |
| BF16 | F32 | 1024 × 1024 | 18.569 | 1.939 | 9.58× | 3.458 | 2.063 |
| F64 | BF16 | 1024 × 1024 | 18.238 | 2.091 | 8.72× | 3.136 | 3.277 |
| F32 | F32 | 1024 × 1024 | 1.351 | 0.610 | 2.21× | 3.206 | 1.806 |
| F32 | F32 | 512 × 512 T | 4.153 | 0.563 | 7.38× | 1.206 | 0.869 |
| F32 | BF16 | 512 × 512 T | 4.291 | 0.569 | 7.55× | 1.144 | 0.864 |

GoAI led the FP64 control in all 20 configurations. Against the faster
of the two controls GoAI led eight cases on eight workers and two on
one worker, reaching 3.44× for the narrow adapter. The comparison includes
storage conversions and uses eager operations. No fused LAMB kernel was
measured. Eight-worker mixed and transposed steps added 64–224 bytes
of dispatch allocations. The dense F32 case fell from 608 to 464 bytes.

All ten parameter tensors matched baseline bitwise after seven updates.
Maximum absolute differences were below 2.78e-16 against the FP64 control
and 9.54e-7 against the lower precision control. Tests check both norms,
moments, update directions, zero norms, offset views and transposed gradients.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`8730d7612` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/lamb_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup step.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-lamb-20270101/timings.csv)

## ARM64 MARS updates on Apple M2 Pro, 2027-01-01

For a single-worker clipped FP32 update with BF16 gradients, the update
kernel accounted for 61% of sampled time and the clipping pass for 30%.
The new ARM64 kernel processes four independent coordinates per group.
It retains FP64 state, the two bias-correction divisions and the ordered
clipping sum. When a group produces a NaN, scalar execution resumes
before that group writes weights, momentum, variance or previous gradients.
The first step and disabled correction retain scalar arithmetic.

Selected median milliseconds per optimizer step. Each GoAI column shows
previous → new. Torch gives the faster eager PyTorch 2.12.1 median with
FP64 or reduced precision state. GoAI always uses FP64 state.
T indicates a transposed gradient and clipping uses radius one.

| Clip | Parameter / gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| Off | F32 / BF16 | 4096 × 16 | 0.136 → 0.099 | 0.123 | 0.073 → 0.063 | 0.523 |
| Off | F32 / BF16 | 1024 × 1024 | 2.162 → 1.574 | 1.766 | 0.526 → 0.390 | 1.011 |
| Off | BF16 / BF16 | 1024 × 1024 | 2.391 → 1.843 | 2.143 | 0.572 → 0.448 | 1.172 |
| Off | F32 / F32 | 512 × 512 T | 0.689 → 0.625 | 0.694 | 0.205 → 0.212 | 0.829 |
| On | F32 / BF16 | 4096 × 16 | 0.259 → 0.178 | 0.145 | 0.175 → 0.143 | 0.591 |
| On | F32 / BF16 | 1024 × 1024 | 4.251 → 2.849 | 2.085 | 2.021 → 1.727 | 1.432 |
| On | BF16 / BF16 | 1024 × 1024 | 4.492 → 3.130 | 2.481 | 2.338 → 1.761 | 1.522 |
| On | F32 / F32 | 1024 × 1024 | 4.160 → 2.777 | 1.881 | 1.997 → 1.661 | 1.276 |

GoAI led the matched FP64 control in all 40 settings. Against the faster
PyTorch control it led all 20 unclipped settings, reaching 8.32× on the
eight-worker adapter. PyTorch led 15 of 20 clipped settings. No fused
third-party MARS kernel was measured. GoAI improved over baseline in
38 of 40 settings. Both eight-worker unclipped transpose medians rose,
by 3.3% with F32 gradients and 1.9% with BF16 gradients.

All 20 parameter tensors matched baseline bitwise after seven updates.
Direct vector tests check both input widths, offset buffers, partial groups
and NaN replay against single-element updates. Repeat the
[mixed MARS procedure](#mixed-mars-training-on-apple-m2-pro-2027-01-01)
with complete baseline `471972028` and this revision.
[Raw timings for both controls](../internal/benchcompare/leadership/evidence/m2-mars-neon-20270101/timings.csv)

## Mixed MARS training on Apple M2 Pro, 2027-01-01

Index reconstruction alone took 23% of samples across BF16 MARS steps
with and without clipping. Dense updates now form the corrected gradient
in worker tiles. Clipping computes the norm in logical element order,
then recomputes the correction while applying the scale. This removes
one persistent FP64 buffer per parameter, saving 8 MiB for each
1024 × 1024 matrix. The two moments and previous gradient still use
24 MiB for that shape. Strided parameters and overlapping inputs share
a lazily allocated fallback buffer sized for the largest such parameter.
Warmed Go allocations rose from 8–202 to 240–288 bytes per call.

Selected median milliseconds per optimizer step on eight workers. T
indicates a transposed gradient. Clipping uses radius one. The eager
PyTorch 2.12.1 controls use the same equations with persistent buffers.
FP64 state matches GoAI. The second control uses FP32 state except with
F64 parameters. The comparison includes storage conversions.

| Clip | Parameter | Gradient | Shape | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---|---:|---:|---:|---:|---:|
| Off | F32 | BF16 | 4096 × 16 | 1.018 | 0.074 | 13.75× | 0.623 | 0.521 |
| Off | F16 | F16 | 1024 × 1024 | 19.740 | 0.566 | 34.85× | 1.710 | 1.119 |
| Off | BF16 | BF16 | 1024 × 1024 | 18.844 | 0.569 | 33.14× | 1.820 | 1.127 |
| Off | F32 | F32 | 1024 × 1024 | 0.619 | 0.488 | 1.27× | 1.892 | 0.891 |
| Off | F32 | BF16 | 512 × 512 T | 4.098 | 0.210 | 19.52× | 0.956 | 0.727 |
| On | F32 | BF16 | 4096 × 16 | 1.108 | 0.175 | 6.33× | 0.697 | 0.588 |
| On | F16 | F16 | 1024 × 1024 | 21.419 | 2.101 | 10.20× | 2.544 | 1.461 |
| On | BF16 | BF16 | 1024 × 1024 | 20.468 | 2.042 | 10.03× | 2.532 | 1.498 |
| On | F32 | F32 | 1024 × 1024 | 4.733 | 1.948 | 2.43× | 2.636 | 1.216 |
| On | F32 | BF16 | 512 × 512 T | 4.493 | 0.818 | 5.49× | 1.146 | 0.852 |

GoAI led the FP64 control in all 20 eight-worker cases and 15 of 20
single-worker cases. Against the faster PyTorch control, GoAI led 14 on
eight workers and three on one worker. The best ratio was 7.04× on the
unclipped narrow adapter. No dedicated fused MARS kernel was tested.

All 20 parameter tensors matched baseline bitwise after seven updates.
Maximum absolute differences against the FP64 and lower precision
controls were below 0.000367 and 0.006836 respectively. The tests
also check both moments, previous gradients, skipped steps, toggling
correction and clipping, offset views and aliased inputs.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`82e966a16` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/mars_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup, alternating two gradients to keep
the correction active.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-mars-20270101/timings.csv)

## ARM64 Sophia updates on Apple M2 Pro, 2027-01-01

The update loop accounted for 96% of a single-worker FP32 profile.
NEON now processes eight independent coordinates at a time. Momentum
rounds the previous-state contribution before the multiply-add. The
curvature average rounds the new estimate contribution first. The
kernel checks for NaNs before committing a group so the scalar tail
can replay it from unchanged state. Nonpositive or nonfinite floors
keep the scalar step.

Median milliseconds per warmed optimizer step. Each GoAI column shows
previous → new. The PyTorch columns give the faster of two eager
implementations of the same recurrence, using FP64 or reduced precision
state. GoAI retains FP64 state. T indicates a transposed gradient.

| Parameter | Gradient | Shape | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.127 → 0.047 | 0.063 | 0.073 → 0.031 | 0.302 |
| F32 | F16 | 1024 × 1024 | 2.033 → 0.792 | 0.941 | 0.457 → 0.245 | 0.539 |
| F32 | BF16 | 1024 × 1024 | 1.966 → 0.727 | 0.931 | 0.445 → 0.217 | 0.552 |
| F16 | F16 | 1024 × 1024 | 2.230 → 1.000 | 1.235 | 0.502 → 0.264 | 0.743 |
| BF16 | BF16 | 1024 × 1024 | 2.226 → 1.002 | 1.338 | 0.501 → 0.264 | 0.742 |
| BF16 | F32 | 1024 × 1024 | 2.143 → 0.920 | 1.186 | 0.484 → 0.251 | 0.653 |
| F64 | BF16 | 1024 × 1024 | 1.990 → 0.999 | 1.809 | 0.454 → 0.273 | 0.886 |
| F32 | F32 | 1024 × 1024 | 1.900 → 0.655 | 0.782 | 0.429 → 0.210 | 0.427 |
| F32 | F32 | 512 × 512 T | 0.634 → 0.333 | 0.382 | 0.190 → 0.119 | 0.353 |
| F32 | BF16 | 512 × 512 T | 0.665 → 0.361 | 0.364 | 0.195 → 0.134 | 0.374 |

GoAI led all 20 step medians, reaching 9.73× the faster eager PyTorch
2.12.1 control on the eight-worker adapter. The single-worker BF16
transpose was within 1% and effectively tied. No dedicated fused Sophia
kernel was tested. Separate curvature refreshes improved 1.13–2.00×
over baseline. PyTorch led nine of 20 refresh comparisons, including
the eight-worker dense FP32 refresh at 0.073 versus 0.224 ms.

All ten parameter tensors matched baseline bitwise after seven steps.
Direct tests check both input widths, offset buffers, partial groups and
replay at several NaN positions. Follow the [mixed Sophia procedure](#mixed-sophia-on-apple-m2-pro-2027-01-01)
with complete baseline `e7cba0354` and this revision.
[Raw timings for steps, refreshes and both controls](../internal/benchcompare/leadership/evidence/m2-sophia-neon-20270101/timings.csv)

## Mixed Sophia on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes accounted for 60% of sampled time across
the BF16 optimizer and curvature passes. Sophia now uses bounded tiles
for mixed updates, including strided matrix gradients. The momentum and
diagonal curvature remain FP64. The ordinary positive finite denominator
floor uses inline max. Exceptional inputs retain the math.Max rules.
Independent curvature updates run in parallel on large tensors.

Selected median milliseconds per warmed call with eight workers. T
indicates a transposed input. Step uses a fixed Hessian estimate.
Refresh updates the moving average with a supplied estimate. This excludes
the model pass used to obtain that estimate. Eager PyTorch 2.12.1 uses
the same equations with reusable buffers and includes input conversions.
The first control matches GoAI's FP64 state. The second uses FP32 state
except for F64 parameters.

| Operation | Parameter | Input | Shape | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---|---:|---:|---:|---:|---:|
| Step | F32 | BF16 | 4096 × 16 | 0.837 | 0.069 | 12.23× | 0.347 | 0.260 |
| Step | F32 | BF16 | 1024 × 1024 | 13.417 | 0.326 | 41.21× | 0.964 | 0.444 |
| Step | BF16 | BF16 | 1024 × 1024 | 14.263 | 0.361 | 39.53× | 0.969 | 0.576 |
| Step | F32 | F32 | 1024 × 1024 | 0.695 | 0.317 | 2.19× | 1.016 | 0.390 |
| Step | F32 | F32 | 512 × 512 T | 4.538 | 0.153 | 29.75× | 0.466 | 0.309 |
| Refresh | F32 | BF16 | 1024 × 1024 | 4.944 | 0.135 | 36.70× | 0.152 | 0.118 |
| Refresh | BF16 | BF16 | 1024 × 1024 | 4.944 | 0.136 | 36.29× | 0.155 | 0.118 |
| Refresh | F32 | F32 | 1024 × 1024 | 0.624 | 0.249 | 2.50× | 0.139 | 0.060 |

GoAI led the faster PyTorch control on all ten eight-worker steps by
1.23–3.80×. PyTorch led all single-worker comparisons and eight of ten
eight-worker refreshes. No dedicated fused Sophia kernel was measured.
Dispatch allocated 64–176 bytes per call. Background system activity
affected the eight-worker results, so small differences are inconclusive.

After seven steps all ten parameter tensors matched baseline bitwise.
Maximum absolute differences were below 0.000245 and 0.001954 versus the
FP64 and lower precision controls respectively. Tests compare momentum,
curvature and weights through intermittent refreshes and check exceptional
floors, negative curvature, offset views and transposed inputs.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`7051de4eb` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/sophia_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup step or refresh.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-sophia-20270101/timings.csv)

## Mixed Prodigy on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes accounted for 56% of a BF16 step profile.
Prodigy now loads mixed inputs into small tiles, sharing the strided
gradient reader with Adam-mini. The displacement dot product starts at
zero for each parameter. The denominator continues in element order
across parameters. This keeps the distance estimate on its original
trajectory. Independent half-precision weight writes run in parallel.

Median milliseconds per warmed optimizer step on eight workers. T
indicates a transposed gradient. The eager PyTorch 2.12.1 controls use
the same recurrence with persistent buffers. FP64 state matches GoAI.
The other control uses FP32 state except with FP64 parameters.

| Parameter | Gradient | Shape | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---:|---:|---:|---:|---:|
| F32 | BF16 | 4096 × 16 | 0.663 | 0.186 | 3.56× | 1.783 | 1.480 |
| F32 | F16 | 1024 × 1024 | 10.314 | 2.236 | 4.61× | 4.316 | 3.187 |
| F32 | BF16 | 1024 × 1024 | 10.282 | 2.267 | 4.54× | 4.141 | 3.001 |
| F16 | F16 | 1024 × 1024 | 21.028 | 2.348 | 8.95× | 4.621 | 3.175 |
| BF16 | BF16 | 1024 × 1024 | 20.104 | 2.196 | 9.15× | 4.400 | 3.437 |
| BF16 | F32 | 1024 × 1024 | 19.639 | 2.113 | 9.29× | 4.682 | 3.102 |
| F64 | BF16 | 1024 × 1024 | 10.817 | 2.629 | 4.12× | 4.389 | 4.424 |
| F32 | F32 | 1024 × 1024 | 1.379 | 1.418 | 0.97× | 5.028 | 2.793 |
| F32 | F32 | 512 × 512 T | 2.638 | 0.824 | 3.20× | 2.439 | 1.960 |
| F32 | BF16 | 512 × 512 T | 2.768 | 0.838 | 3.30× | 2.208 | 1.869 |

GoAI led the FP64 control on all 20 settings. Against the faster of the
two controls it led ten cases on eight workers and two on one worker.
The narrow adapter reached 7.95× on eight workers, though GoAI itself
was faster on one worker there. The unchanged dense FP32 control slowed
2.8% on eight workers. Dispatch increased BF16 parameter step allocations
from 16 to 128 bytes. These comparisons use eager tensor operations and
include storage conversions. No third-party fused Prodigy kernel was tested.

All ten parameter tensors matched baseline bitwise after seven updates.
Maximum absolute differences versus the FP64 and lower precision controls
were below 0.000245 and 0.003907 respectively. Tests compare all state
and parameters against a scalar walk with bias correction, growth caps,
warmup safeguards, offset views, zero gradients and missing gradients.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`cfbfc2a1a` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/prodigy_compare.py /tmp/before /tmp/after`.
The initial distance is 1/1024 to produce visible half updates. Weight
decay is 0.01. Eight rounds alternate order at one and eight workers.
Each sample times six updates after one warmup step.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-prodigy-20270101/timings.csv)

## Schedule-Free training on Apple M2 Pro, 2027-01-01

Scalar tensor writes accounted for 38% of samples across BF16 AdamW,
SGD and mode changes. Schedule-Free reconstructs the training point from
its two FP64 sequences, so it can write parameter tiles without reading
their previous values. The shared optimizer code gathers strided gradients
and converts half storage in bounded tiles. Overlapping inputs and strided
parameters retain sequential updates. Eval and Train also write the
requested point directly from FP64 state.

Selected medians in milliseconds per warmed call with eight workers.
Switch measures an Eval and Train round trip. T denotes a transposed
gradient. PyTorch 2.12.1 uses eager tensor operations for the same
recurrence with persistent buffers. The FP64 control matches GoAI's
state precision. The other control uses FP32 except for F64 parameters.
Neither uses a dedicated fused Schedule-Free optimizer.

| Operation | Shape | Parameter | Gradient | Before | After | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---|---:|---:|---:|---:|---:|
| AdamW | 4096 × 16 | F32 | BF16 | 0.879 | 0.072 | 12.15× | 0.470 | 0.409 |
| AdamW | 1024 × 1024 | BF16 | BF16 | 15.694 | 0.405 | 38.74× | 1.157 | 0.759 |
| AdamW | 1024 × 1024 | F32 | F32 | 0.600 | 0.378 | 1.59× | 1.171 | 0.742 |
| AdamW | 512 × 512 T | F32 | BF16 | 3.532 | 0.171 | 20.62× | 0.641 | 0.535 |
| SGD | 4096 × 16 | F32 | BF16 | 0.542 | 0.043 | 12.61× | 0.265 | 0.231 |
| SGD | 1024 × 1024 | F16 | F16 | 10.783 | 0.236 | 45.68× | 0.656 | 0.422 |
| SGD | 1024 × 1024 | BF16 | BF16 | 10.357 | 0.235 | 44.07× | 0.681 | 0.441 |
| Switch | 1024 × 1024 | F16 | — | 15.113 | 0.275 | 54.96× | 0.205 | 0.173 |
| Switch | 1024 × 1024 | BF16 | — | 13.270 | 0.289 | 45.89× | 0.281 | 0.199 |
| Switch | 1024 × 1024 | F32 | — | 11.422 | 0.241 | 47.42× | 0.240 | 0.172 |
| Switch | 1024 × 1024 | F64 | — | 12.046 | 0.248 | 48.50× | 0.300 | 0.305 |

All 40 optimizer step medians led the matching FP64 control. Against the
faster PyTorch control, GoAI led all 20 steps on eight workers and two on
one worker. PyTorch led three of four mode switches at both worker counts.
Dispatch now allocates 160–241 bytes per call across these fixtures.

After seven updates all 20 parameter tensors matched baseline bitwise.
Maximum absolute differences were below 1.59e-9 against the FP64 control
and 1.85e-4 against the lower precision control. Tests compare both
sequences, second moments and visible parameters to the scalar path
through warmup and repeated mode changes, including offset views.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`24f510e88` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/schedulefree_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six steps or round trips after one optimizer warmup step.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-schedulefree-20270101/timings.csv)

## Paired Adam-mini blocks on Apple M2 Pro, 2027-01-01

The single-worker profile placed 94% of samples in the block update.
Interleaving two full blocks gives the processor two independent sums of
squared gradients without changing the order within either block. The
pair uses two fixed-size conversion tiles per worker. An unpaired block
and a short final block keep the existing loop. Dense blocks shorter than
128 elements still use the grouped conversion path.

Median milliseconds per warmed step. Each GoAI column shows previous →
new. T indicates a transposed gradient. PyTorch 2.12.1 uses eager tensor
operations and FP64 optimizer state, matching GoAI.

| Shape | Parameter | Gradient | GoAI 1 worker | Torch 1 | GoAI 8 workers | Torch 8 |
|---|---|---|---:|---:|---:|---:|
| 4096 × 16 | F32 | BF16 | 0.131 → 0.130 | 0.114 | 0.055 → 0.052 | 0.321 |
| 1024 × 1024 | F32 | F16 | 2.229 → 1.469 | 1.793 | 0.465 → 0.336 | 0.854 |
| 1024 × 1024 | F32 | BF16 | 2.144 → 1.425 | 1.839 | 0.443 → 0.313 | 0.841 |
| 1024 × 1024 | F16 | F16 | 2.539 → 1.696 | 1.812 | 0.504 → 0.379 | 0.827 |
| 1024 × 1024 | BF16 | BF16 | 2.420 → 1.639 | 2.234 | 0.496 → 0.379 | 0.849 |
| 1024 × 1024 | BF16 | F32 | 2.354 → 1.600 | 2.109 | 0.481 → 0.358 | 0.880 |
| 1024 × 1024 | F64 | BF16 | 2.552 → 1.780 | 1.533 | 0.520 → 0.372 | 0.643 |
| 1024 × 1024 | F32 | F32 | 2.176 → 1.332 | 1.790 | 0.441 → 0.312 | 0.790 |
| 512 × 512 T | F32 | F32 | 0.708 → 0.510 | 0.588 | 0.191 → 0.151 | 0.360 |
| 512 × 512 T | F32 | BF16 | 0.707 → 0.506 | 0.669 | 0.190 → 0.151 | 0.356 |

The nine affected cases improved 1.39–1.63× on one worker and 1.26–1.42×
on eight. The 16-column adapter is an unchanged control. GoAI led the FP64
comparison in eight of ten one-worker cases and all ten on eight workers.
Against the faster of both PyTorch controls, including reduced precision,
GoAI led one case on one worker and nine on eight. No fused third-party
Adam-mini kernel was measured.

All ten parameter tensors matched baseline bitwise after seven updates.
Tests also compare FP64 momentum and block variance against the scalar walk
across odd block counts, partial blocks, multiple tiles and offset views.
Repeat the [mixed Adam-mini procedure](#mixed-adam-mini-on-apple-m2-pro-2027-01-01)
with complete baseline `0d016ae44` and this revision.
[Raw timings and allocations for both controls](../internal/benchcompare/leadership/evidence/m2-adammini-pairs-20270101/timings.csv)

## Mixed Adam-mini on Apple M2 Pro, 2027-01-01

Scalar tensor reads and writes accounted for most of a 16.3 ms BF16
optimizer step. The new path partitions complete blocks across workers.
Each block folds squared gradients in order while updating its FP64
momentum, then applies the shared second moment. Small blocks share
conversion buffers. Larger blocks carry the same sum across tiles.
Overlapping storage and strided parameters keep the scalar walk.

Median milliseconds per warmed optimizer step on eight workers. T
indicates a transposed gradient. The two PyTorch 2.12.1 columns use the
same row-block equations with reusable buffers and eager tensor operations.
The first matches GoAI's FP64 optimizer state. The second uses FP32 state
except for F64 parameters, which retain FP64 state in both controls.

| Shape | Parameter | Gradient | GoAI before | GoAI after | Speedup | Torch FP64 | Torch lower precision |
|---|---|---|---:|---:|---:|---:|---:|
| 4096 × 16 | F32 | BF16 | 0.9461 | 0.0635 | 14.91× | 0.3052 | 0.2215 |
| 1024 × 1024 | F32 | F16 | 14.1852 | 0.3595 | 39.46× | 0.5560 | 0.3042 |
| 1024 × 1024 | F32 | BF16 | 14.1753 | 0.3372 | 42.04× | 0.5531 | 0.3033 |
| 1024 × 1024 | F16 | F16 | 16.8605 | 0.3709 | 45.45× | 0.5303 | 0.4234 |
| 1024 × 1024 | BF16 | BF16 | 16.0249 | 0.3660 | 43.79× | 0.5726 | 0.4323 |
| 1024 × 1024 | BF16 | F32 | 14.8017 | 0.3585 | 41.29× | 0.5815 | 0.3754 |
| 1024 × 1024 | F64 | BF16 | 14.6006 | 0.3812 | 38.31× | 0.4044 | 0.4087 |
| 1024 × 1024 | F32 | F32 | 2.1846 | 0.3285 | 6.65× | 0.5682 | 0.2534 |
| 512 × 512 T | F32 | F32 | 3.1399 | 0.1599 | 19.64× | 0.3521 | 0.2712 |
| 512 × 512 T | F32 | BF16 | 3.5448 | 0.1576 | 22.49× | 0.3594 | 0.2466 |

On eight workers GoAI led all ten FP64 controls and seven of the faster
controls, reaching 3.49× on the narrow adapter. PyTorch led every one-worker
case. GoAI improved 1.15–7.50× over baseline on one worker. Parallel
dispatch added 144 bytes per step on the square matrices. The single-worker
steps allocated zero. No fused third-party Adam-mini kernel was measured.

After seven updates all ten parameter tensors matched the prior GoAI
build bitwise. Maximum absolute differences against the FP64 control were
0.001221 for F16 parameters and below 1.12e-16 elsewhere. The lower
precision control differed by up to 0.003907. Separate tests compare
momentum, variance and parameters with the scalar walk for custom block
sizes, offset views, zero gradients and transposed gradients.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`e7886cfe3` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/adammini_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup, including storage conversions.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-adammini-20270101/timings.csv)

## Mixed Adafactor on Apple M2 Pro, 2027-01-01

Scalar tensor reads accounted for 44% of sampled time in the BF16 matrix
step. Adafactor now widens half gradients and gathers transposed matrices
into the existing FP64 update buffer. Four rows share each column write,
preserving the order of both moment reductions. Large independent updates
run in parallel. The two RMS reductions stay in parameter order.

Median milliseconds per warmed optimizer step with eight workers. T marks
a transposed gradient. Both PyTorch columns use FP64 optimizer state.

| Shape | Parameter | Gradient | GoAI before | GoAI after | Speedup | Torch single tensor | Torch foreach |
|---|---|---|---:|---:|---:|---:|---:|
| 4096 × 16 | F32 | BF16 | 0.623 | 0.219 | 2.84× | 0.555 | 0.607 |
| 1024 × 1024 | F32 | F16 | 9.250 | 2.313 | 4.00× | 2.434 | 2.659 |
| 1024 × 1024 | F32 | BF16 | 9.265 | 2.325 | 3.99× | 2.436 | 2.529 |
| 1024 × 1024 | F16 | F16 | 20.755 | 2.407 | 8.62× | 2.413 | 2.561 |
| 1024 × 1024 | BF16 | BF16 | 19.873 | 2.368 | 8.39× | 2.525 | 2.563 |
| 1024 × 1024 | BF16 | F32 | 16.965 | 2.057 | 8.25× | 2.543 | 2.648 |
| 1024 × 1024 | F64 | BF16 | 9.232 | 2.398 | 3.85× | 2.285 | 2.413 |
| 1024 × 1024 | F32 | F32 | 6.371 | 2.008 | 3.17× | 2.417 | 2.589 |
| 512 × 512 T | F32 | F32 | 2.249 | 0.639 | 3.52× | 0.986 | 1.033 |
| 512 × 512 T | F32 | BF16 | 2.373 | 0.699 | 3.39× | 0.961 | 1.006 |

One-worker improvements ranged from 2.08× to 5.56× over baseline.
GoAI led the faster PyTorch 2.12.1 median on 19 of 20 settings, by up
to 2.53×. The F16 eight-worker result was effectively tied. PyTorch led
with F64 parameters and BF16 gradients on eight workers. Background
macOS analysis was active. Large parallel steps added 288–368 bytes of
Go allocations for dispatch. The small adapter case allocated zero.

The comparison uses identical stored values and rounds parameters back to
their storage type each step. PyTorch copies to reusable FP64 parameter
and gradient buffers to match GoAI state precision. These timings include
conversion. Native reduced-precision optimizer state is outside this test.
GoAI adds epsilon to squared gradients while PyTorch clamps its variance
estimate. After seven updates all ten parameter tensors matched baseline
bitwise. Maximum absolute differences against both PyTorch paths were
0.00048828125 for F16 parameters and 3.34e-16 or less elsewhere.
Tests check momentum, clipping, offsets, aliased gradients and moment
state across successive updates.

Use this revision's `nn/optim_mixed_bench_test.go` on baseline
`48763d18d` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` and run
`python3 internal/benchcompare/adafactor_compare.py /tmp/before /tmp/after`.
Eight rounds alternate order at one and eight workers. Each sample
times six updates after one warmup step.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-adafactor-20270101/timings.csv)

## DoRA column kernels on Apple M2 Pro, 2026-12-31

A one-worker profile of the width-1024 Accelerate workspace attributed
43% of sampled time to the direction update and normalization and 51% to
the derivative. The tape and workspace now share FP32 column kernels.
Each column still accumulates in ascending row order. The derivative
squares the rounded norm once per column. ARM64 NEON processes eight
features at a time, keeping FP64 products and divisions and the FP32
rounding points between operations. Short tails and bands containing
zero norms use scalar division rules.

Median µs per warmed forward and backward step. Each GoAI column shows
previous → new workspace time. Workers denote Go and PyTorch settings.
Apple Accelerate manages its own threads. The 1024, 512 and 256 widths
use 16, 64 and 128 rows and ranks 8, 16 and 8 respectively.

| Workers | Width | dX | Pure Go | Accelerate | PyTorch 2.12.1 |
|---|---:|---|---:|---:|---:|
| 1 | 1024 | No | 7343 → 4026 | 4708 → 1521 | 2992 |
| 1 | 1024 | Yes | 7647 → 4343 | 4800 → 1603 | 3128 |
| 1 | 512 | No | 2118 → 1289 | 1226 → 432 | 810 |
| 1 | 512 | Yes | 2304 → 1467 | 1255 → 459 | 843 |
| 1 | 256 | No | 596 → 382 | 325 → 127 | 268 |
| 1 | 256 | Yes | 687 → 471 | 344 → 145 | 287 |
| 8 | 1024 | No | 1904 → 1507 | 1405 → 1029 | 1556 |
| 8 | 1024 | Yes | 2036 → 1622 | 1523 → 1132 | 1700 |
| 8 | 512 | No | 820 → 723 | 468 → 365 | 766 |
| 8 | 512 | Yes | 924 → 827 | 501 → 402 | 812 |
| 8 | 256 | No | 454 → 404 | 187 → 130 | 523 |
| 8 | 256 | Yes | 508 → 463 | 204 → 147 | 549 |

Accelerate workspace medians were 1.50–4.04× faster than eager PyTorch
with differentiation through the norm. Pure Go led in five eight-worker
cases. PyTorch led pure Go on one worker and at width 512 with dX on
eight. The tape also improved on one worker. On eight workers the largest
tape regression was 869 → 906 µs for Accelerate at width 512 without dX.
Media analysis ran in the background. Small changes may be noise.

All 54 workspace outputs and gradients matched the prior GoAI results
bitwise. Maximum absolute error against PyTorch remained below 4.86e-6.
An independent scalar oracle checks zero columns, unaligned bands,
vector tails and in-place derivatives.

Follow the [DoRA training procedure](#dora-training-on-apple-m2-pro-2026-12-31)
with complete baseline `bda534578` and this revision. Pass the previous
BLAS binary as the fourth argument to include both versions of both
workspaces. Eight rounds alternate order and time ten steps per sample.
[Raw tape and workspace measurements](../internal/benchcompare/leadership/evidence/m2-dora-columns-20261231/timings.csv)

```sh
python3 internal/benchcompare/dora_training_compare.py /tmp/old-cpu /tmp/dora-cpu /tmp/dora-blas /tmp/old-blas
```

## DoRA training on Apple M2 Pro, 2026-12-31

A width-1024 DoRA step allocated 25.4 MB on Accelerate. The direction,
normalized weights and their gradients accounted for most of it.
`nn.NewDoRAWorkspace` uses two full matrices. Forward combines the
low-rank update and base while accumulating column norms. Backward
computes dX before replacing the normalized weights with their gradient,
then transforms that gradient in place. It differentiates through the
norm, including the projection term. Tall rank-8 and rank-16 ARM64
gradients now pack the right side once and distribute four-row tiles.
Apple AMX also handles the wider low-rank update and weight gradient.

Median µs per warmed forward and backward step with eight Go workers
or PyTorch intra-op threads. Accelerate controls its own worker count.
Pure Go shows previous tape → new tape → workspace. Accelerate shows
tape → workspace. Both train A, B and the column magnitudes. The base
stays frozen and dX requests the input gradient.

| Rows | Width | Rank | dX | Pure Go | Accelerate | PyTorch 2.12.1 |
|---|---:|---:|---|---:|---:|---:|
| 16 | 1024 | 8 | No | 4449 → 3883 → 2613 | 3079 → 1883 | 1802 |
| 16 | 1024 | 8 | Yes | 4573 → 3743 → 2781 | 3100 → 1977 | 1895 |
| 64 | 512 | 16 | No | 1414 → 1317 → 924 | 923 → 611 | 845 |
| 64 | 512 | 16 | Yes | 1452 → 1438 → 1005 | 938 → 633 | 879 |
| 128 | 256 | 8 | No | 610 → 684 → 452 | 503 → 190 | 571 |
| 128 | 256 | 8 | Yes | 733 → 727 → 499 | 525 → 209 | 594 |

Eager PyTorch led both 1024-wide cases and all one-worker comparisons.
The Accelerate workspace led at widths 256 and 512 with eight workers.
The unchanged width-256 matrix shapes showed a 12% slower tape median
without dX. Another CPU benchmark started late in this shared-machine
run. The width-1024 Accelerate workspace without dX allocated 400 Go
bytes per step after warmup. This excludes setup, persistent storage,
native allocations and optimizer updates. The two retained FP32 weight
buffers alone require 8 MiB at width 1024. Use a fixed batch size and
consume the borrowed results before the next forward.

GoAI accumulates column reductions in FP64. PyTorch uses native FP32
norms and a differentiable scale. Across 54 outputs and gradients the
maximum absolute difference was below 4.86e-6 and the maximum relative
L2 error was below 5.85e-6. Each workspace matched its own backend's tape
bitwise, including zero columns, transposed views and updated parameters.

Use Go 1.27.5. For the previous CPU tape, build with this revision's
benchmark and workspace files and baseline `95cca713a` CPU kernels.
Eight alternating rounds time ten steps per sample on one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-dora-workspace-20261231/timings.csv)

```sh
CGO_ENABLED=0 go test -c -o /tmp/dora-cpu ./nn
go test -tags=blas -c -o /tmp/dora-blas ./nn
python3 internal/benchcompare/dora_training_compare.py /tmp/old-cpu /tmp/dora-cpu /tmp/dora-blas
```

## ARM64 NF4 lookup on Apple M2 Pro, 2026-12-31

Sharing one decoded base across two QLoRA layers requires a third decode
on the return pass. In the previous one-worker test that made the
1024-wide workspace slower than the tape. A scalar Go table of 16 scaled
codes per block slowed standalone reconstruction by 7% in a pilot.
The ARM64 kernel instead holds the table in NEON registers. It multiplies
all 16 codes by the block scale in FP64, narrows once, then looks up the
four bytes of each FP32 weight using the low and high nibbles in order.
It handles FP32 destinations with at least 16384 elements in complete
64-value blocks. Other shapes and FP64 destinations keep the Go loop.

Median µs per warmed forward and backward step. Each GoAI column shows
previous → new workspace time. The 1024-wide fixture uses 16 rows and
rank 8. The 512-wide fixture uses 64 rows and rank 16. Input includes
dX. Stack chains two layers, shares one buffer and computes all gradients.

| Workers | Width | Mode | Pure Go | Accelerate | Torch decode | Torch dense |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 1024 | Adapter | 716 → 486 | 422 → 194 | 2224 | 90 |
| 1 | 1024 | Input | 1109 → 863 | 528 → 299 | 2350 | 205 |
| 1 | 1024 | Stack | 2589 → 1839 | 1383 → 685 | 4788 | 414 |
| 1 | 512 | Adapter | 426 → 365 | 197 → 144 | 612 | 84 |
| 1 | 512 | Input | 645 → 588 | 248 → 206 | 649 | 138 |
| 1 | 512 | Stack | 1377 → 1202 | 580 → 407 | 1287 | 256 |
| 8 | 1024 | Adapter | 366 → 312 | 225 → 205 | 859 | 89 |
| 8 | 1024 | Input | 518 → 488 | 350 → 335 | 937 | 201 |
| 8 | 1024 | Stack | 1119 → 1030 | 807 → 793 | 1915 | 419 |
| 8 | 512 | Adapter | 375 → 353 | 141 → 96 | 525 | 83 |
| 8 | 512 | Input | 508 → 484 | 198 → 153 | 557 | 136 |
| 8 | 512 | Stack | 1069 → 999 | 446 → 322 | 1136 | 253 |

On one worker the 1024-wide Accelerate stack now took 685 µs versus
902 µs on the updated tape. The eight-worker workspace improvement
for that case was only 1.7%. macOS media analysis was active and small
differences are inconclusive. Workers denote Go and PyTorch thread
settings. Accelerate manages its own threads.

The best ratio was 11.45× at 16 rows with adapter gradients only
(2223.61 / 194.27 µs). Eager PyTorch 2.12.1 unpacked the same NF4 bytes
using tensor operations. This result cannot establish performance against
a fused NF4 library. The predecoded dense control led throughout.

The 24 saved tape and workspace results matched the previous revision
byte for byte. Tests cover all byte values, offsets, signed zeros,
subnormals, infinities, NaNs, tail lengths and destination bounds.
Follow the [shared QLoRA procedure](#shared-qlora-decoding-on-apple-m2-pro-2026-12-31)
with complete baseline `de2f8ae94` and this revision. Use the command
below to include both workspace versions. Eight rounds alternate order
and time ten steps per sample.
[Raw tape and workspace timings](../internal/benchcompare/leadership/evidence/m2-nf4-neon-20261231/timings.csv)

```sh
python3 internal/benchcompare/nf4_training_compare.py --compare-reuse /tmp/nf4-cpu /tmp/nf4-blas /tmp/nf4-export /tmp/old-cpu /tmp/old-blas
```

## Shared QLoRA decoding on Apple M2 Pro, 2026-12-31

A 1024 × 1024 base alone allocated 4 MiB on every forward pass. Use
`nn.NewQLoRAWorkspace` with a common `nn.QLoRAScratch` to share one FP32
base across same-shaped layers. Each layer still has its own
[LoRA workspace buffers](#lora-workspace-on-apple-m2-pro-2026-12-31).
Each forward decodes the frozen NF4 weights. Backward needs them only
for dX and decodes again if another pass used the shared buffer. Sharing
serializes access. Complete 64-value blocks in large tensors now decode
four weights per iteration on both the tape and workspace paths.

Median µs per warmed FP32 forward and backward pass with eight Go workers
or PyTorch threads. Accelerate controls its own worker count. Each GoAI
column shows previous tape → updated tape → workspace. Adapter trains
A and B. Input also returns dX. Stack chains two different layers with
one shared buffer and computes all adapter and input gradients.

| Rows × width × rank | Mode | Pure Go | Accelerate | Torch decode | Torch dense |
|---|---|---:|---:|---:|---:|
| 16 × 1024 × 8 | Adapter | 613 → 610 → 394 | 462 → 424 → 223 | 873 | 93 |
| 16 × 1024 × 8 | Input | 749 → 761 → 549 | 571 → 568 → 356 | 986 | 210 |
| 16 × 1024 × 8 | Stack | 1450 → 1380 → 1202 | 1154 → 1107 → 833 | 2064 | 421 |
| 64 × 512 × 16 | Adapter | 509 → 510 → 391 | 300 → 247 → 135 | 522 | 84 |
| 64 × 512 × 16 | Input | 684 → 674 → 524 | 345 → 317 → 214 | 564 | 137 |
| 64 × 512 × 16 | Stack | 1339 → 1338 → 1106 | 680 → 610 → 463 | 1104 | 261 |

For the 1024-wide stack the Accelerate workspace reduced Go allocations
from 9.52 MB to 560 bytes per step. On one worker the extra decode
made that stack 1.3% slower than the updated Accelerate tape and 3.7%
slower than the updated pure Go tape. The pure Go input case at width
1024 regressed 1.7% on the updated tape with eight workers. Background
macOS analysis and compilation were active. Small differences are noisy.

Eager PyTorch 2.12.1 unpacked the exported nibbles with tensor operations,
indexed the FP64 codebook and multiplied by FP64 block scales before
casting to FP32. This measures an eager implementation, with no fused
NF4 library. The Accelerate workspace was up to 3.91× faster at eight
workers. The dense control retained every decoded base and was faster
throughout. All 52 workspace outputs and gradients at eight workers
matched their respective GoAI tapes bitwise. Maximum absolute differences
from PyTorch were zero for Accelerate and below 2.15e-6 for pure Go.

Use Go 1.27.5. Build the previous binaries with this revision's workspace
files and benchmark but restore `nn/nf4.go` from `9aabc49de`. The driver
only invokes their tape cases. Eight alternating rounds time ten steps
per sample after warmup, excluding quantization, setup and optimizer steps.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-nf4-workspace-20261231/timings.csv)

```sh
CGO_ENABLED=0 go test -c -o /tmp/nf4-cpu ./nn
go test -tags=blas -c -o /tmp/nf4-blas ./nn
mkdir -p /tmp/nf4-export
GOAI_BENCH_NF4_EXPORT=/tmp/nf4-export /tmp/nf4-cpu -test.run=^$ -test.bench='^BenchmarkNF4Training$' -test.benchtime=1x
python3 internal/benchcompare/nf4_training_compare.py /tmp/nf4-cpu /tmp/nf4-blas /tmp/nf4-export /tmp/old-cpu /tmp/old-blas
```

## LoRA workspace on Apple M2 Pro, 2026-12-31

The allocation profile for rank 8 and width 256 attributed 74% of bytes
to fresh FP32 storage. For fixed batches, `nn.NewLoRAWorkspace` reuses
matrix destinations and transpose views. Forward recomputes the frozen
projection and both adapter products. Backward accepts a supplied
cotangent or seeds ones and optionally computes dX. Update the adapter
matrices in place between passes. Each workspace holds one pending
forward pass. Consume or copy its borrowed results before the next pass.
Recorded graphs and hooks continue to use `LoRALinear.Forward`.

Median µs per warmed forward and backward step with eight Go workers
or PyTorch threads. Each GoAI column shows tape → workspace. The BLAS
backend uses Apple Accelerate, which manages its own threads. Pure Go
accumulates in FP64. Accelerate and PyTorch use native FP32 products.

| Tokens | Width | Rank | dX | Pure Go | Accelerate | PyTorch 2.12.1 |
|---|---:|---:|---|---:|---:|---:|
| 16 | 1024 | 8 | No | 277.87 → 235.85 | 102.53 → 65.80 | 87.49 |
| 16 | 1024 | 8 | Yes | 432.83 → 385.32 | 216.88 → 181.99 | 205.06 |
| 64 | 512 | 16 | No | 397.77 → 314.44 | 143.81 → 70.02 | 79.70 |
| 64 | 512 | 16 | Yes | 566.82 → 464.28 | 211.17 → 122.03 | 133.39 |
| 128 | 256 | 8 | No | 328.35 → 239.32 | 120.90 → 57.79 | 68.15 |
| 128 | 256 | 8 | Yes | 466.78 → 367.09 | 172.66 → 91.68 | 101.65 |
| 32 | 512 | 32 | No | 297.06 → 235.90 | 91.07 → 41.13 | 61.03 |
| 32 | 512 | 32 | Yes | 405.60 → 332.56 | 136.80 → 76.74 | 100.03 |

Both workspaces improved over their own tapes in all 16 combinations
of shapes and worker settings. Accelerate led eager PyTorch by 1.04–1.48×.
PyTorch led pure Go throughout. Small differences may be noise. The
Accelerate workspace allocated 112 bytes per step versus 398–1128 kB on
tape. These are Go allocations during steady state. Construction, the
first pass, native allocator costs and optimizer updates are excluded.
For M rows, input width I, output width O and rank R, persistent FP32
buffers hold 2MO + 2MR + IR + RO elements, plus 2MI when requesting
dX and MO more for its implicit ones seed.

The workspace matched its backend's tape bitwise, including nonuniform
cotangents, changed weights and transposed views. Across the eight
fixtures at eight workers, maximum absolute differences from PyTorch were
zero for Accelerate and below 7.46e-9 for pure Go. The comparison uses
the [same data and scaling as the tape benchmark](#low-rank-training-on-apple-m2-pro-2026-12-31).
Eight alternating rounds time 100 steps per sample on one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-lora-workspace-20261231/timings.csv)

```sh
CGO_ENABLED=0 go test -c -o /tmp/lora-cpu ./nn
go test -tags=blas -c -o /tmp/lora-blas ./nn
python3 internal/benchcompare/lowrank_training_compare.py --workspace /tmp/lora-cpu /tmp/lora-blas
```

## Low-rank training on Apple M2 Pro, 2026-12-31

The default ARM64 CPU backend now uses widened NEON tiles for narrow
rank-8 and rank-16 matrix products. The first adapter weight gradient
can read transposed activations directly. On Apple M2 the short expansion
and second weight gradient can also use AMX. Full row tiles avoid the
scalar transposed path when differentiating a frozen 1024-wide projection.

Median microseconds per FP32 LoRA forward and backward pass, excluding
optimizer updates. Both adapter matrices train. The dX cases also request
the gradient that earlier layers need. The base weight stays frozen.

| Tokens | Width | Rank | dX | GoAI 1 worker | PyTorch 1 | GoAI 8 workers | PyTorch 8 |
|---|---:|---:|---|---:|---:|---:|---:|
| 16 | 1024 | 8 | No | 541 → 455 | 92 | 318 → 311 | 94 |
| 16 | 1024 | 8 | Yes | 2529 → 858 | 209 | 836 → 481 | 234 |
| 64 | 512 | 16 | No | 611 → 450 | 84 | 468 → 401 | 83 |
| 64 | 512 | 16 | Yes | 914 → 708 | 137 | 674 → 584 | 139 |
| 128 | 256 | 8 | No | 407 → 309 | 71 | 381 → 332 | 71 |
| 128 | 256 | 8 | Yes | 585 → 472 | 102 | 540 → 475 | 102 |
| 32 | 512 | 32 | No | 303 → 314 | 63 | 300 → 295 | 63 |
| 32 | 512 | 32 | Yes | 467 → 478 | 103 | 424 → 413 | 101 |

At width 1024 with dX the speedup was 2.95× on one worker and 1.74×
on eight. Eight-worker allocations fell from 747 to 656 kB per call.
The rank-32 controls slowed by 2.4–3.7% on one worker. The machine was
shared, so small changes may be noise. Eager PyTorch 2.12.1 was faster
in every case. GoAI widens FP32 operands for FP64 accumulation. PyTorch
uses native FP32 matrix multiplication. All 28 outputs and gradients
matched the baseline bitwise, with maximum absolute difference below
7.46e-9 against PyTorch.

Use this revision's `nn/lowrank_training_bench_test.go` on baseline
`5ae3de3fb` and this revision. Build each with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn`. Run
`python3 internal/benchcompare/lowrank_training_compare.py /tmp/before /tmp/after`
from the repository root. Eight rounds alternate implementation order,
timing 100 steps per sample. All matrices use the same deterministic
nonzero pattern and alpha is twice the rank. Each pass seeds the output
with ones. [Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-lowrank-training-20261231/timings.csv)

## Uneven expert batches on Apple M2 Pro, 2026-12-31

Five of eight experts in the 256-token top-2 fixture received 67–77
rows. Each missed the partial AMX tile path above 64 rows. The default
FP32 CPU kernel now handles partial batches through 256 rows, limiting
the larger batches to 65536 padded left elements and widths up to 1024.
Small projections also accept three to seven rows and weight gradients
with three to seven contributing tokens. The existing kernel clears the
unused rows of the final tile and writes only live rows.

Median milliseconds per complete forward and backward step. Hidden width
is twice model width. Each cell under GoAI shows before → after.

| Tokens | Width | Experts | Top k | GoAI 1 worker | PyTorch 1 | GoAI 8 workers | PyTorch 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 6.950 → 4.513 | 1.534 | 2.374 → 2.059 | 1.848 |
| 512 | 128 | 64 | 2 | 18.921 → 19.477 | 7.996 | 6.271 → 5.635 | 7.962 |
| 1024 | 64 | 128 | 2 | 16.095 → 16.171 | 9.549 | 6.329 → 6.346 | 9.449 |
| 128 | 64 | 8 | 8 | 2.776 → 2.706 | 1.277 | 1.377 → 1.365 | 1.555 |
| 256 | 64 | 8 | 6 | 6.055 → 3.945 | 1.653 | 2.270 → 1.921 | 1.877 |
| 128 | 128 | 16 | 16 | 13.475 → 13.623 | 4.771 | 5.034 → 5.056 | 4.739 |
| 128 | 128 | 32 | 2 | 8.823 → 7.322 | 2.989 | 3.484 → 2.545 | 3.021 |
| 144 | 384 | 4 | 2 | 32.177 → 13.360 | 4.263 | 6.919 → 4.723 | 4.623 |

The wider four-expert case assigned 69–76 tokens per expert and improved
2.41× on one worker and 1.46× on eight. Its eight-worker allocation rose
from 27.08 to 27.46 MB. The largest slowdown was 2.9% on one worker at
64 experts. Eager PyTorch 2.12.1 led all one-worker comparisons and four
of eight on eight workers. macOS media analysis was active during timing
and another prefill job was present at the start. Treat small differences
as noise on this shared machine.

All 836 GoAI outputs and gradients matched the baseline bitwise. Maximum
absolute error against PyTorch was below 2.24e-7. Tests cover transposed
and padded inputs, concurrent calls, short contractions and NaN replay.

Repeat the [routed combination procedure](#routed-expert-combination-on-apple-m2-pro-2026-12-31)
using this revision's `nn/moe_routed_bench_test.go` on both baseline
`1ea4a3151` and this revision. Eight alternating rounds time five steps
per sample across all eight exported fixtures.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-expert-tiles-20261231/timings.csv)

## Expert product gradients on Apple M2 Pro, 2026-12-31

On consuming FP32 training tapes, a matched SwiGLU branch owns the
gradient produced by the down projection. The product derivative now
saves the activation gradient in a worker buffer before replacing the
private gradient with the up projection gradient. SiLU backward finishes
before that worker can reuse the buffer. When only one side is trainable,
the requested product can use the private gradient directly. The same
branch matching now runs on one worker. Requested intermediates, hooks,
broadcasting and backend overrides retain their ordinary gradient rules.

Median milliseconds and decimal MB allocated per FP32 forward and backward
step on eight workers. These include the router and every active gradient.

| Tokens | Width | Experts | Top k | Before ms | After ms | Before MB | After MB | PyTorch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 2.344 | 2.360 | 11.86 | 10.90 | 1.857 |
| 512 | 128 | 64 | 2 | 5.967 | 5.989 | 43.16 | 41.29 | 7.801 |
| 1024 | 64 | 128 | 2 | 6.158 | 6.054 | 36.25 | 34.26 | 9.090 |
| 128 | 64 | 8 | 8 | 1.357 | 1.341 | 7.55 | 6.62 | 1.539 |
| 256 | 64 | 8 | 6 | 2.259 | 2.145 | 12.35 | 11.04 | 1.857 |
| 128 | 128 | 16 | 16 | 5.043 | 4.841 | 31.94 | 27.82 | 4.620 |

Allocated bytes fell across all twelve worker and shape combinations.
On one worker, four medians rose by 0.4–6.4%, with the largest slowdown
at 256 tokens and top-2 of eight. Dense top-16 fell from 14.90 to
13.28 ms there. Eager PyTorch 2.12.1 led all six one-worker cases and
three on eight workers. Small timing differences on this shared machine
are inconclusive. The archived run followed completion of concurrent
builds and tests that overlapped the initial pilot.

All 720 outputs and gradients matched the previous GoAI build bitwise,
with maximum absolute error below 9.7e-8 against PyTorch. Tests also
compare training only gate, up or down weights against the component
graph. Repeat the [routed combination procedure](#routed-expert-combination-on-apple-m2-pro-2026-12-31)
with baseline `2ef275d4e` and this revision. Eight alternating rounds
time five steps per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-expert-gradients-20261231/timings.csv)

## Expert matrix packing on Apple M2 Pro, 2026-12-31

A 64-step allocation profile of the 16-expert dense training case attributed
23% of allocated bytes to left matrix panels. Concurrent expert products
exhausted the two shared buffers. Single FP32 AMX projections with up to
512 output columns and 65536 padded left elements now reuse the existing
Go pack pool. Each column worker still borrows its own right panel.
The short serial path keeps its combined loan. Larger products and shared
QKV retain their previous scratch policy.

Median milliseconds and decimal MB allocated per FP32 forward and backward
step on eight workers, including routing and all active gradients.

| Tokens | Width | Experts | Top k | Before ms | After ms | Before MB | After MB | PyTorch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 2.680 | 2.668 | 12.89 | 12.03 | 1.903 |
| 512 | 128 | 64 | 2 | 6.750 | 6.697 | 42.58 | 43.28 | 8.139 |
| 1024 | 64 | 128 | 2 | 6.686 | 6.666 | 35.77 | 36.29 | 9.567 |
| 128 | 64 | 8 | 8 | 1.712 | 1.519 | 9.96 | 7.60 | 1.577 |
| 256 | 64 | 8 | 6 | 2.462 | 2.378 | 13.33 | 12.41 | 1.954 |
| 128 | 128 | 16 | 16 | 5.842 | 5.348 | 40.62 | 31.79 | 4.799 |

Dense top-16 allocated 22% fewer bytes. The two largest sparse expert
counts allocated 1–2% more. One-worker medians changed by less than 2%
and PyTorch led all six there. Eager PyTorch 2.12.1 led three cases on
eight workers. Another single-core benchmark was active on this shared
machine, so small timing differences are inconclusive. All 720 GoAI
outputs and gradients matched the baseline bitwise. Maximum absolute
error against PyTorch was below 9.7e-8.

Repeat the [routed combination procedure](#routed-expert-combination-on-apple-m2-pro-2026-12-31)
with baseline `3a6c2cc82` and this revision, using the same six fixtures,
eight alternating rounds and five steps per sample.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-expert-scratch-20261231/timings.csv)

## Routed expert combination on Apple M2 Pro, 2026-12-31

The dense eight-expert training profile showed repeated scaling, scattering
and gradient allocations. The new host operation reads the flattened gate
indices and expert batches directly. It writes weighted rows into token
order, preserving expert order and rounding each product before addition.
Backward computes each expert gradient and gate dot product together.
It avoids concatenating the expert outputs and materializing scaled copies.

Larger dense batches can now use the same parallel expert execution as
sparse batches. This extension requires at least 128 tokens and four active
experts and bounds the packed output to 4194304 elements. If all experts
are selected, each sees every token in input order. The router can skip
ranking and the all-ones mask while still normalizing the gate weights and
updating the load counts. Explicit routes, custom recorders and anomaly
detection retain the component operations.

Median milliseconds per FP32 forward and backward step on eight workers.
Each includes routing, active experts, combination, input gradients and
all participating parameter gradients. PyTorch 2.12.1 used the same
weights and inputs and checked the selected expert sets. The hidden
width is twice the model width.

| Tokens | Width | Experts | Top k | GoAI before | GoAI after | Speedup | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 2.795 | 2.740 | 1.02× | 1.918 |
| 512 | 128 | 64 | 2 | 7.285 | 7.029 | 1.04× | 8.223 |
| 1024 | 64 | 128 | 2 | 7.686 | 6.874 | 1.12× | 9.196 |
| 128 | 64 | 8 | 8 | 3.807 | 1.691 | 2.25× | 1.635 |
| 256 | 64 | 8 | 6 | 6.096 | 2.458 | 2.48× | 1.907 |
| 128 | 128 | 16 | 16 | 13.362 | 5.862 | 2.28× | 4.919 |

GoAI led the 64- and 128-expert cases on eight workers. PyTorch led
the other four and all one-worker comparisons. The 128-expert case
fell from 39.83 to 36.09 MB per call. At top-16 of 16, allocations
fell from 3859 to 2424 per step while bytes rose from 38.40 to 40.64 MB.
The machine was shared and the smallest differences may be noise.

All 720 outputs and gradients matched the previous GoAI build byte for
byte. Maximum absolute differences from PyTorch were below 9.7e-8.
Parity tests compare the component graph in both tape modes, including
biased selection and inactive experts. The operation tests also cover
repeated indices and malformed routing inputs.

Keep `nn/moe_routed_bench_test.go` on baseline 532b1f549 and this revision.
Build the nn test binaries using Go 1.27.5 and
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn`. Create an empty directory
and run the baseline binary with `GOAI_BENCH_MOE_EXPORT` set to its absolute
path and flags `-test.run=^$ -test.bench=^BenchmarkRoutedMoE$ -test.benchtime=1x`.
From the repository root run `python3 internal/benchcompare/moe_expert_compare.py`
with absolute paths to the before binary, after binary and export directory.
Eight alternating rounds time five steps per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-routed-combine-20261231/timings.csv)

## Parallel expert training on Apple M2 Pro, 2026-12-31

The packed MoE training graph evaluated each active expert in sequence.
Host workers now run independent SwiGLU branches with private recorders.
The caller replays the ordinary operations on its tape in expert order.
During consuming backward walks the tape checks the gather, projection,
activation, multiplication and concatenation dependencies before running
the branches concurrently. Workers compute private gradients and the
caller merges them in reverse tape order. Hooked backward walks, anomaly
checks, requested intermediate gradients and cross-branch dependencies
retain the ordinary reverse walk.

In the 128-expert pilot, concurrent projections contended for the two
shared AMX packing slots. The resulting temporary allocations raised the
step from about 40 to 46 MB. Compact projections now obtain both panels
from one worker-local buffer with separate alignment for each panel.

Median milliseconds per FP32 forward and backward step on eight workers.
Each includes routing, active experts, combination, input gradients and
all participating parameter gradients. PyTorch 2.12.1 used the same
weights and inputs and checked that each token selected the same experts.
The hidden width is twice the model width.

| Tokens | Width | Experts | Top k | GoAI before | GoAI after | Speedup | PyTorch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 5.532 | 2.611 | 2.12× | 1.760 |
| 512 | 128 | 64 | 2 | 18.260 | 5.981 | 3.05× | 7.323 |
| 1024 | 64 | 128 | 2 | 14.502 | 6.738 | 2.15× | 8.413 |
| 128 | 64 | 8 | 8 | 3.310 | 3.349 | 0.99× | 1.472 |

GoAI led the two larger sparse cases. PyTorch led both eight-expert
cases and all one-worker comparisons. The dense control stayed on the
existing graph and slowed about 1% with eight workers. On one worker
the 128-expert step rose from 14.88 to 15.50 ms. With eight workers its
allocations rose from 39.54 to 39.67 MB per step. The machine was shared.

All 640 output and gradient tensors matched the prior GoAI binary byte
for byte. The largest absolute difference from PyTorch was below 9.7e-8.
Tests cover shared and frozen weights, aliased projections, retained
intermediates, hooks, anomaly detection and routing overrides.

Build the nn test binaries from 0756f385f and this revision with Go 1.27.5
using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`. Create an empty directory
and run the baseline binary with `GOAI_BENCH_MOE_EXPORT` set to its absolute
path and flags `-test.run=^$ -test.bench=^BenchmarkRoutedMoE$ -test.benchtime=1x`.
From the repository root run `python3 internal/benchcompare/moe_expert_compare.py`
with absolute paths to the before binary, after binary and export directory.
Eight alternating rounds time five steps per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-moe-experts-20261231/timings.csv)

## Activation training on Apple M2 Pro, 2026-12-31

A profile of the 128-expert training step showed scalar exponentials
in SiLU and its backward pass. The default ARM64 kernels now widen
pairs of FP32 activations in registers and reuse the exact FP64
exponential and stable sigmoid calculations. The scalar loops handle
odd tails and exceptional inputs. Softplus forward uses tiles of 128
exponentials with the existing log1p formula. Sigmoid backward splits
independent gradients over workers starting at 131072 elements.

Median milliseconds on eight workers. Activation rows include forward,
a nonuniform cotangent and the input gradient. The MoE rows include
routing, active experts and all participating parameter and input gradients.
The GoAI measurements include tape creation. PyTorch 2.12.1 used eager
CPU autograd on the same fixtures.

| FP32 workload | Size | Before | After | Speedup | PyTorch |
|---|---|---:|---:|---:|---:|
| SiLU | 2048 | 0.0388 | 0.0138 | 2.82× | 0.0191 |
| Sigmoid | 2048 | 0.0190 | 0.0084 | 2.26× | 0.0153 |
| Softplus | 2048 | 0.0491 | 0.0223 | 2.20× | 0.0223 |
| SiLU | 1048576 | 3.902 | 1.276 | 3.06× | 0.632 |
| Sigmoid | 1048576 | 2.639 | 0.867 | 3.04× | 0.380 |
| Softplus | 1048576 | 5.321 | 2.431 | 2.19× | 1.229 |
| Top-2 MoE | 256 tokens, 8 experts | 6.699 | 5.711 | 1.17× | 1.829 |
| Top-2 MoE | 512 tokens, 64 experts | 23.169 | 19.273 | 1.20× | 8.636 |
| Top-2 MoE | 1024 tokens, 128 experts | 19.862 | 15.836 | 1.25× | 9.851 |
| Dense MoE control | 128 tokens, 8 experts | 4.660 | 3.523 | 1.32× | 1.640 |

PyTorch led all four MoE shapes and the larger activations. On one
worker the 1048576-element SiLU case fell from 16.97 to 4.38 ms and
PyTorch took 2.36 ms. Large sigmoid gradients added two allocations per
call on eight workers. All 664 output and gradient tensors matched the
previous GoAI build byte for byte. Maximum absolute differences from
PyTorch were below 2.39e-7 for activations and 9.69e-8 for MoE.
Tests also cover signed zeros, nonfinite values, worker and tile
boundaries and the original indexing errors for malformed cotangents.

Keep `nn/activation_training_bench_test.go` on baseline 94e326df4 and
this revision. Build with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn`. Export the routed models
as in the next section. Run
`python3 internal/benchcompare/activation_training_compare.py` from the
repository root with absolute paths to the before binary, after binary
and export directory. Eight alternating rounds time 12 activation calls
and five MoE steps per sample at one and eight workers on a shared machine.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-activation-training-20261231/timings.csv)

## Routed expert training on Apple M2 Pro, 2026-12-31

The 128-expert training profile attributed 24% of single-worker CPU
samples to the portable FP32 matrix band and 14% to the four-row
transposed product. Top-k routing gives each expert a different batch
size. The default M2 kernel now pads the last 16-row tile for compact
projections and writes only the active rows. The weight gradient can
also use short contractions over the routed tokens. Products still
accumulate in feature order in FP64. Small single projections run on
the caller to avoid a worker barrier per expert.

For sparse softmax routing with at most 16 selections, training reuses
the score row and ranking buffers and skips the final normalization of
discarded weights. The tape still computes the differentiable weights.
Tests compare expert IDs with TopKGating across ties, adjacent scores,
underflow and nonfinite inputs. Biased routing retains its sigmoid rule.

Median milliseconds per FP32 forward and backward step with eight workers.
Each step includes the router, active SwiGLU projections, expert mixture,
input gradient and all participating parameter gradients. Each fixture
uses a hidden width twice the model width. PyTorch 2.12.1 loaded GoAI's
exported model and input, verified the selected expert sets and computed
the same task with eager CPU autograd.

| Tokens | Width | Experts | Top k | GoAI before | GoAI after | PyTorch |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8 | 2 | 7.187 | 6.648 | 2.060 |
| 512 | 128 | 64 | 2 | 33.851 | 22.919 | 8.415 |
| 1024 | 64 | 128 | 2 | 21.954 | 19.401 | 10.201 |
| 128 | 64 | 8 | 8 | 4.435 | 4.354 | 1.707 |

The 64-expert step fell from 46.74 to 23.11 ms on one worker. The
dense control rose from 5.09 to 5.14 ms. On eight workers the 128-expert
case fell from 18617 to 16894 allocations per step and from 41.60 to
39.54 MB. PyTorch led every shape. All 640 outputs and gradients matched
the previous GoAI binary byte for byte. The largest absolute difference
from PyTorch was below 9.7e-8. The machine was shared. A run overlapping
a separate compilation and test suite was discarded.

Build the nn test binaries from 3adce6e07 and this revision using Go 1.27.5
and `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`. Create an empty directory
and run the baseline binary with `GOAI_BENCH_MOE_EXPORT` set to its absolute
path and flags `-test.run=^$ -test.bench=^BenchmarkRoutedMoE$ -test.benchtime=1x`.
From the repository root run `python3 internal/benchcompare/moe_expert_compare.py`
with absolute paths to the before binary, after binary and export directory.
Eight alternating rounds time five steps per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-moe-projections-20261231/timings.csv)

## Ordered router reductions on Apple M2 Pro, 2026-12-31

The router profile showed time spent clearing temporary storage and
checking the selected loss inside the expert loops. The parallel balance
path now retains at most one 4 MiB probability buffer. Each worker
overwrites its rows before the ordered reduction reads them. Concurrent
calls use separate buffers. ARM64 adds 16 experts at a time in blocks of
128 tokens for widths divisible by 16, preserving token order per expert.
The optional ARM64 SIMD build now uses the same exact FP32-to-FP64
exponential sum as the default build.

Median milliseconds on eight workers for detached loss and logit gradient
from precomputed logits. Both means the sum of load balancing and z-loss.
The PyTorch 2.12.1 column uses the fastest median of the three equivalent
CPU formulations described in the next section.

| Objective | Tokens × width | Default before → after | SIMD before → after | PyTorch |
|---|---|---:|---:|---:|
| Both FP32 | 256 × 8 | 0.024 → 0.023 | 0.033 → 0.023 | 0.047 |
| Both FP32 | 4096 × 64 | 0.580 → 0.518 | 0.854 → 0.527 | 0.650 |
| Both FP32 | 8192 × 128 | 1.549 → 1.383 | 2.764 → 1.352 | 1.106 |
| Z-loss FP32 | 64 × 128256 | 4.554 → 4.163 | 12.354 → 3.928 | 3.724 |

At 8192 × 128 the combined default FP64 result fell from 1.769 to
1.335 ms against PyTorch at 2.191 ms. Default FP32 allocated 4.26 MB
per call, down from 5.66 MB, excluding retained storage. PyTorch led
both larger FP32 widths in the table. On one worker the combined default
FP32 case at 8192 × 128 slowed from 4.50 to 4.64 ms, while SIMD fell
from 9.80 to 4.68 ms. Standalone default FP32 z-loss at 4096 × 64 took
0.446 ms versus 0.429 ms before on eight workers. The machine was shared.

All 20 fixtures matched the prior loss and every gradient element in both
builds. Tests check nonzero initial accumulators, partial blocks, uneven
widths, stale NaN buffers and concurrent calls.

Build the nn test binaries from cdf83f0f0 and this revision with Go 1.27.5
using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn` both with and without
`GOEXPERIMENT=simd`. From the repository root run
`GOAI_ROUTER_DIRECT_BASELINE=1 python3 internal/benchcompare/router_training_compare.py`
with absolute paths in order before, after, SIMD before, SIMD after.
Eight alternating rounds time three calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-router-fold-20261231/timings.csv)

## MoE router losses on Apple M2 Pro, 2026-12-31

The standalone z-loss backward pass evaluated every exponential twice.
Load balancing also materialized a full FP64 token-by-expert matrix in
forward. The CPU kernels now process independent rows concurrently,
reuse row exponentials and fold probabilities into each expert in
token order. The temporary matrix for parallel balance holds at most
524288 values or one wide row. A serial worker needs just one row.
The FP64 backward pass can store exponentials in the gradient itself.

Use `nn.MoERouterLossAndGrad` for the sum of load balancing and z-loss.
It shares the softmax between both terms and returns the detached sum
and gradient with respect to the gate logits. The top-one assignments
remain frozen. `nn.MoEBalanceLossAndGrad` and `nn.ZLossAndGrad` compute
the individual objectives. The standalone z-loss accepts arbitrary
logits. Cross-entropy with an integrated z-loss is a separate operation.

Median milliseconds on eight workers for loss and logit gradient from
precomputed FP32 logits. The load-balancing weight is 0.01 and the
z-loss coefficient is 0.001. The PyTorch 2.12.1 column uses the fastest
median of eager autograd, an analytic gradient using softmax and
logsumexp, and an analytic gradient sharing shifted exponentials.
The benchmarks include assignment counting for balance and exclude
expert execution. Only the taped GoAI columns include tape creation.

| Objective | Tokens × width | Previous tape | New tape | One pass | PyTorch |
|---|---|---:|---:|---:|---:|
| Both | 256 × 8 | 0.125 | 0.068 | 0.026 | 0.047 |
| Both | 4096 × 64 | 8.658 | 1.410 | 0.481 | 0.586 |
| Both | 8192 × 128 | 33.092 | 3.329 | 1.186 | 0.961 |
| Balance | 8192 × 128 | 14.792 | 2.109 | 1.268 | 0.559 |
| Z-loss | 8192 × 128 | 18.896 | 1.158 | 0.599 | 0.495 |
| Z-loss | 64 × 128256 | 144.320 | 5.328 | 3.143 | 3.114 |

At 8192 × 128 the combined FP32 call fell from 29.43 MB on the previous
tape to 16.16 MB on the new tape and 5.66 MB in one pass. PyTorch led
there in FP32. In FP64 the combined call took 1.413 ms against 1.794 ms
in PyTorch. With one worker PyTorch led both larger FP32 router batches.
The machine was shared. The less than 1% difference on the largest
vocabulary is too small to establish a reliable lead.

All 20 loss and gradient fixtures matched the previous GoAI binary byte
for byte. Maximum absolute differences against the PyTorch implementations
were 1.50e-8 for FP32 loss and 3.64e-12 for FP32 gradients, and 8.89e-16
and 6.78e-21 respectively for FP64. Tests also compare the gradient with
the scalar formula across padded and transposed inputs and tile boundaries.

Keep `nn/router_training_bench_test.go` on baseline 82fde3a99 and this
revision. Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
both with and without `GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/router_training_compare.py` with absolute
paths in order before, after, SIMD before, SIMD after. Eight alternating
rounds measure three calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-router-training-20261231/timings.csv)

## Batched token gradients on Apple M2 Pro, 2026-12-31

A single-worker profile of dense FP32 GRPO at 64 × 128256 attributed
52% of sampled CPU time to exponentials and 35% to the gradient loop.
The gradient includes an ordered correction at the first maximum. Workers
now process four independent rows together so each correction can advance
without waiting for another row. The loop splits at target columns to
avoid testing every vocabulary entry. Narrow rows and incomplete batches
keep a single-row calculation. The implementation uses the same dense
gradient buffer and preserves the order of every row's subtraction chain.

Median milliseconds for token scoring, GRPO loss and dense logit gradients
on eight workers. Direct columns use `nn.TokenLossAndGrad`. Tape columns
use `nn.TokenLogProbs` followed by `nn.GRPOLoss` and backward. PyTorch
2.12.1 used the faster median of log-softmax with gather and unreduced
cross entropy. Both PyTorch paths differentiate through the loss.
Inputs are precomputed logits, with the same layouts as the next section.

| Tokens × vocabulary | Layout | Tape before → after | Direct before → after | PyTorch |
|---|---|---:|---:|---:|
| 32 × 4096 | Dense | 0.295 → 0.196 | 0.166 → 0.132 | 0.274 |
| 32 × 4096 | Padded | 0.231 → 0.203 | 0.165 → 0.130 | 0.315 |
| 32 × 4096 | Masked | 0.230 → 0.204 | 0.166 → 0.133 | 0.263 |
| 128 × 32000 | Dense | 4.931 → 4.080 | 2.916 → 2.373 | 2.673 |
| 128 × 32000 | Padded | 4.789 → 4.007 | 2.907 → 2.311 | 2.798 |
| 128 × 32000 | Masked | 4.834 → 4.052 | 2.918 → 2.310 | 2.684 |
| 64 × 128256 | Dense | 9.474 → 8.038 | 5.694 → 4.608 | 5.122 |
| 64 × 128256 | Padded | 9.242 → 7.856 | 5.666 → 4.521 | 5.434 |
| 64 × 128256 | Masked | 9.511 → 7.913 | 5.650 → 4.518 | 5.083 |

With one worker, dense 64 × 128256 GRPO fell from 25.93 to 18.74 ms
on the direct path against 19.64 ms in PyTorch. The direct path had
lower medians on all 18 fixtures at both worker counts in this run.
Some differences were under 1% and the machine was shared. PyTorch still
led the ordinary GoAI tape at the two larger vocabulary sizes. Compare
within rounds because background CPU load varied across runs.

Four short SIMD tape medians regressed in the four-call samples. A repeat
with 128 calls per sample measured 1.07–1.11× speedups for all six short
cases. All 18 fixtures matched the previous GoAI binary byte for byte
in both builds. Tests cover tied maxima, coincident targets, signed zeros,
masked values and partially filled batches in FP32 and FP64.

Build the nn test binaries from 0e1a0e562 and this revision with Go 1.27.5
using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn` both with and without
`GOEXPERIMENT=simd`. From the repository root run
`GOAI_TOKEN_DIRECT_BASELINE=1 python3 internal/benchcompare/token_direct_compare.py`
with absolute paths in order before, after, SIMD before, SIMD after.
Eight alternating rounds time four calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-gradient-rows-training-20261231/timings.csv)
and the [longer SIMD comparison](../internal/benchcompare/leadership/evidence/m2-gradient-rows-training-20261231/recheck.csv)
include the fixed-weight gradient cases.

## Token loss and logit gradients on Apple M2 Pro, 2026-12-31

The 64 × 128256 FP32 GRPO profile showed two full vocabulary exponential
passes, one for token scoring and one for the logit gradient.
`nn.TokenLogProbsAndGrad` finishes each row with supplied token weights.
`nn.TokenLossAndGrad` runs a scalar objective on a private tape and
uses its score gradients as weights. Both return detached results.
The host path stores exponentials directly in the eventual logit gradient.
At 64 × 128256 the GRPO call allocated 32.84 MB, essentially the same
as the original tape. The dense gradient alone occupies 32.83 MB.

A negative infinity near the start of a row also forced the default
ARM64 kernel to evaluate almost all remaining exponentials serially.
The FP32 path now bounds the shifted exponent below at −700. Its
exponential and all smaller values round to positive zero in FP32.
The FP64 path retains its original range check.

Median milliseconds on eight workers for scoring, GRPO loss and the
dense logit gradient from existing logits. Padded rows have 64 unused
values. Masked rows set one of the first two logits to negative infinity,
always keeping the target finite. PyTorch 2.12.1 used the faster median
of log-softmax with gather and unreduced cross entropy, both with autograd.

| Tokens × vocabulary | Layout | Previous tape | New tape | TokenLossAndGrad | PyTorch |
|---|---|---:|---:|---:|---:|
| 32 × 4096 | Dense | 0.229 | 0.227 | 0.171 | 0.276 |
| 32 × 4096 | Padded | 0.227 | 0.230 | 0.164 | 0.294 |
| 32 × 4096 | Masked | 0.415 | 0.228 | 0.163 | 0.273 |
| 128 × 32000 | Dense | 3.109 | 3.080 | 2.145 | 1.752 |
| 128 × 32000 | Padded | 3.093 | 3.112 | 2.081 | 1.879 |
| 128 × 32000 | Masked | 7.877 | 3.085 | 2.060 | 1.725 |
| 64 × 128256 | Dense | 6.035 | 6.042 | 4.039 | 3.352 |
| 64 × 128256 | Padded | 6.035 | 6.109 | 4.006 | 3.683 |
| 64 × 128256 | Masked | 15.680 | 5.993 | 3.946 | 3.363 |

GoAI led the three 4096-vocabulary GRPO cases and PyTorch led both
larger sizes. On one worker masked 64 × 128256 GRPO took 116.04 ms
before, 25.86 ms with the new API and 19.75 ms in PyTorch.
For fixed weights on eight workers, masked 64 × 128256 fell from 16.04
to 4.21 ms against PyTorch at 3.22 ms. Across all 18 fixtures, scores
or loss and every gradient element matched the previous default GoAI
binary byte for byte. Maximum absolute differences in the dense gradient
against PyTorch were 9.12e-6 for fixed weights and 1.37e-7 for GRPO.

Keep `nn/logprobs_training_bench_test.go` on baseline fb556f95d and
this revision. Build the nn test binaries with Go 1.27.5 using
`CGO_ENABLED=0 go test -c -o /tmp/name ./nn` both with and without
`GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/token_direct_compare.py` with absolute
paths in order before, after, SIMD before, SIMD after. Eight alternating
rounds measure four calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-token-direct-training-20261231/timings.csv)

## One-pass preference training on Apple M2 Pro, 2026-12-31

For a terminal preference objective, `nn.KTOAndGrad` returns the loss
and policy gradient. The paired functions `nn.DPOAndGrads`,
`nn.IPOAndGrads`, `nn.CPOAndGrads`, `nn.SimPOAndGrads` and
`nn.ORPOAndGrads` return the loss, chosen gradient and rejected gradient
in that order. These results are detached. Use the existing loss functions
for objectives that will be combined on the caller's tape.

The host implementation computes each margin once and reuses the result.
DPO shares its exponential between softplus and the stable sigmoid.
ORPO shares both probability and log-odds calculations. KTO batches
sigmoids directly from policy and reference values, keeping the ordered
FP64 weighted sum. A 4096-example FP32 KTO profile had 247 KB of
allocations per step. The new tape used 18 KB and one pass used 17 KB.

Median milliseconds for 65536 FP32 examples or pairs on eight workers.
Inputs are precomputed log probabilities and, for KTO, binary feedback.
The measurements include all policy gradients. Only taped columns include
GoAI tape construction. PyTorch 2.12.1 used the fastest median of three
eager implementations including analytic gradients. KTO compares a
conditional reward sign, precomputed signed weights and analytic gradients.
The other five use the pairwise comparison described below.

| Objective | Previous tape | New tape | One pass | PyTorch |
|---|---:|---:|---:|---:|
| KTO | 2.331 | 0.349 | 0.239 | 0.313 |
| DPO | 0.439 | 0.438 | 0.322 | 0.493 |
| IPO | 0.207 | 0.207 | 0.123 | 0.247 |
| CPO | 0.407 | 0.407 | 0.329 | 0.546 |
| SimPO | 0.397 | 0.396 | 0.315 | 0.490 |
| ORPO | 0.612 | 0.619 | 0.422 | 1.122 |

At 4096 FP32 examples on eight workers, one-pass IPO took 8.56 µs
against PyTorch at 12.73 µs, and ORPO took 67.95 against 203.86 µs.
PyTorch led the other four. At 65536 FP32 examples on one worker PyTorch
led all six. Small taped timings varied in both directions. At 32 FP32
pairs on one worker the SimPO tape slowed by about 19%.

All 48 detached fixtures matched the previous GoAI loss and policy
gradients byte for byte. Across the three PyTorch comparisons the maximum
absolute loss and gradient differences were 1.91e-6 and 3.73e-9 in FP32
and 2.79e-13 and 6.94e-18 in FP64.

Keep `nn/kto_training_bench_test.go` on baseline ab62eba2c and this
revision. Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
with and without `GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/preference_training_compare.py` with
absolute paths in order before, after, SIMD before, SIMD after.
Eight alternating rounds measure 32 calls per sample at one and eight
workers. The machine was shared. An earlier run during a concurrent
six-core reference job was discarded.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-preference-direct-training-20261231/timings.csv)

## Pairwise preference training on Apple M2 Pro, 2026-12-31

DPO and IPO allocated 5.77 MB per 65536-pair FP32 training call.
Forward and backward now read typed vectors and widen values during
arithmetic. Logistic objectives batch exponentials in tiles of 128 and
reduce individual loss terms in input order. IPO uses a serial squared
error loop because worker setup slowed its short gradient calculation.
Explicit `nn.Gamma(0)` selects CPO with a zero regularization weight to
avoid restoring the default margin. A disabled penalty skips the product
with the chosen log probability, including when that value is infinite.

Median milliseconds for 65536 FP32 pairs on eight workers. Each call
starts with log probabilities and computes the loss and both policy
gradients. The GoAI timings include tape creation. Reference probabilities
are frozen. Memory figures are decimal MB allocated per GoAI call.

| Objective | Before | After | Speedup | MB before → after | PyTorch |
|---|---:|---:|---:|---:|---:|
| DPO | 3.177 | 0.455 | 6.98× | 5.77 → 0.82 | 0.479 |
| IPO | 1.405 | 0.199 | 7.07× | 5.77 → 0.53 | 0.241 |
| CPO | 2.483 | 0.393 | 6.32× | 3.67 → 0.89 | 0.512 |
| SimPO | 2.788 | 0.413 | 6.74× | 2.62 → 0.85 | 0.466 |
| ORPO | 8.437 | 0.611 | 13.80× | 2.62 → 0.79 | 1.064 |

PyTorch 2.12.1 used the fastest median of eager autograd with softplus,
a log-sigmoid variant and analytic gradients. The latter two precompute
the frozen reference difference where applicable. IPO uses squared
error in all three. At 4096 FP32 pairs on eight workers PyTorch led
all except ORPO. It also led all five at 65536 FP64 pairs on one worker.
On the eight-call samples some small FP64 cases slowed down. A second
eight-round comparison with 512 calls per sample found 32-pair DPO
faster on both worker counts. IPO at 4096 pairs on eight workers still
took 16.22 µs versus 15.90 µs before.

All 40 default-parameter fixtures matched the previous GoAI loss and
both policy gradients byte for byte. Across the PyTorch implementations
maximum absolute loss and gradient differences were 1.91e-6 and 3.73e-9
in FP32 and 2.79e-13 and 6.94e-18 in FP64.

Keep `nn/pair_training_bench_test.go` on baseline fe1c1367e and this
revision. Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
with and without `GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/pair_training_compare.py` with absolute
paths in order before, after, SIMD before, SIMD after. Eight alternating
rounds measure eight calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-pair-training-20261231/timings.csv)
and the [longer FP64 check](../internal/benchcompare/leadership/evidence/m2-pair-training-20261231/recheck.csv)
use the same fixtures.

## GSPO training on Apple M2 Pro, 2026-12-31

Profiling 256 variable-length FP32 responses averaging 512 tokens showed
full-size FP64 copies of both log-probability vectors. The CPU kernel now
widens values while computing four independent response sums together.
Workers split large batches at response boundaries. Each response keeps
its token order and the loss keeps its response order. The tape copies
the length slice so reusing a rollout buffer cannot redirect gradients.
For terminal objectives, `nn.GSPOLossAndGrad` shares a single ratio pass
between the detached loss and the dense policy gradient.

Median microseconds for FP32 loss and policy gradient on eight workers.
Each shape gives response count × mean token count. The variable cases
use eight different lengths with the same total tokens as the uniform
cases. Inputs are precomputed token log probabilities and advantages.
Model execution and rollout collection are outside these timings.

| Shape | Lengths | Previous tape | New tape | One pass | PyTorch |
|---|---|---:|---:|---:|---:|
| 8 × 128 | Uniform | 10.86 | 7.23 | 2.55 | 22.33 |
| 8 × 128 | Variable | 8.20 | 4.27 | 1.92 | 18.57 |
| 64 × 512 | Uniform | 149.45 | 57.27 | 36.99 | 76.49 |
| 64 × 512 | Variable | 129.99 | 46.65 | 27.82 | 60.55 |
| 256 × 512 | Uniform | 561.70 | 134.99 | 94.26 | 141.05 |
| 256 × 512 | Variable | 549.56 | 138.54 | 96.60 | 217.55 |
| 8 × 32768 | Uniform | 930.12 | 257.20 | 183.78 | 151.25 |
| 8 × 32768 | Variable | 901.79 | 270.78 | 187.32 | 402.45 |
| 2048 × 64 | Uniform | 688.90 | 178.88 | 122.45 | 152.34 |
| 2048 × 64 | Variable | 686.14 | 189.26 | 117.62 | 179.32 |

At 256 × 512 variable lengths, FP32 tape allocations fell from 2.62 to
0.53 MB. PyTorch 2.12.1 used the faster median of eager autograd and an
analytic gradient with precomputed clipping bounds and response indices.
It used a reshaped mean for uniform batches and segment reduction for
variable lengths. PyTorch led both dtypes on uniform 8 × 32768, and
its single-worker FP32 result led all uniform cases except 8 × 128.
Across the 20 fixtures, maximum absolute loss and gradient differences
against both PyTorch implementations were 7.46e-9 and 1.46e-11 in FP32
and 1.39e-17 and 1.28e-21 in FP64.

Keep `nn/gspo_training_bench_test.go` on baseline bcb93fa32 and this
revision. Build with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
with and without `GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/gspo_training_compare.py` with absolute
paths in order before, after, SIMD before, SIMD after. Eight alternating
rounds measure eight calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-gspo-training-20261231/timings.csv)

## PPO and GRPO training on Apple M2 Pro, 2026-12-31

A 65536-token FP32 GRPO profile showed scalar exponentials and repeated
conversion of rollout tensors to FP64. The CPU forward and policy gradient
now widen values in tiles of 256 tokens and share the exact exponential
implementation. Workers produce independent terms for batches of 4096
or more and sum them in token order. FP32 GRPO allocations at 65536
tokens fell from 4.98 MB to 0.46 MB on tape and 0.33 MB in one pass.
At 262144 tokens the FP64 tape allocated more scratch space, rising from
2.10 MB to 3.15 MB.

Use `nn.GRPOLossAndGrad` or `nn.PPOClipLossAndGrad` for a terminal objective.
The returned gradient seeds `Tape.BackwardOnceGrad` at the new policy log
probabilities. The detached host path shares the ratios between the loss
and gradient. The existing tape APIs support composing multiple losses.
Explicit `nn.WithKLBeta(0)` uses the clipped PPO objective. Previously the
backend restored a 0.04 penalty even when the caller disabled it.

Median milliseconds on eight workers for loss and the new policy gradient
from precomputed log probabilities. The measurements exclude model forward,
token scoring and rollout generation. PyTorch 2.12.1 used eager autograd
with the same inputs. Its column shows the faster median of ordinary
clipping and a precomputed bound for each fixed advantage. All PPO cases
use epsilon 0.2 and GRPO adds the default 0.04 reference penalty.

| FP32 objective | Tokens | Previous tape | New tape | One pass | PyTorch |
|---|---:|---:|---:|---:|---:|
| PPO | 128 | 0.0116 | 0.0075 | 0.0049 | 0.0372 |
| GRPO | 128 | 0.0128 | 0.0066 | 0.0038 | 0.0578 |
| PPO | 4096 | 0.1960 | 0.0570 | 0.0394 | 0.1000 |
| GRPO | 4096 | 0.2385 | 0.0590 | 0.0401 | 0.1715 |
| PPO | 65536 | 2.9681 | 0.3286 | 0.2573 | 0.5499 |
| GRPO | 65536 | 3.6665 | 0.3830 | 0.2973 | 1.0048 |
| PPO | 262144 | 11.5995 | 0.9042 | 0.6744 | 0.7083 |
| GRPO | 262144 | 14.0421 | 1.0156 | 0.7502 | 1.3259 |

At 262144 FP32 tokens PyTorch led the taped PPO loss. With one worker it
also led both GoAI paths for FP32 at 65536 and 262144 tokens. Across the
16 FP32 and FP64 fixtures, maximum absolute differences from both PyTorch
formulations were 1.87e-9 and 3.23e-16 for loss and 2.33e-10 and 4.34e-19
for policy gradients, respectively. Tests also check the scalar gradient
formula, frozen inputs and a NaN reference when KL is disabled.

Build the nn test binaries on 9341bbf90 with the taped benchmark and
on this revision using Go 1.27.5 and `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
with and without `GOEXPERIMENT=simd`. The baseline only needs
`BenchmarkPolicyTraining`, with the direct branch removed. From the
repository root run `python3 internal/benchcompare/policy_training_compare.py`
with absolute binary paths in order before, after, SIMD before, SIMD after.
Each of eight alternating rounds measures eight calls at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-policy-training-20261231/timings.csv)

## Last-axis L2 training on Apple M2 Pro, 2026-12-31

QKNorm, DeltaNet, normalized GPT, Titans and MaxSim share a helper that
normalizes each vector by the square root of its squared length plus
epsilon. At 1024 × 128 in FP32, the original training profile showed
103 allocations and 4.23 MB per call. The fused operation replaces five
tape nodes with one and recomputes the norm during backward. It preserves
the rounded squares, FP64 sum, rounded norm and separate additions from
the two uses of the input in the square. A zero epsilon stays zero.

Ordinary CPU and BLAS tapes use this path for nonempty FP32 and FP64
inputs of rank two or higher with last dimension greater than one.
Anomaly detection, custom recorders and explicit backend overrides retain
the component operations. The parity tests compare outputs and gradients
on strided inputs with both tape modes. All 20 DeltaNet fixture outputs
and gradients also matched the previous GoAI binary byte for byte.

Median microseconds on eight workers for forward and backward, including
tape construction, with decimal MB allocated per GoAI call. PyTorch
2.12.1 used the same inputs, cotangents and epsilon of 1e-6. The table
uses its faster median between division by the square root and
multiplication by the reciprocal square root.

| Shape and type | Before | After | Speedup | MB before → after | PyTorch |
|---|---:|---:|---:|---:|---:|
| 8 × 64 FP32 | 13.65 | 8.81 | 1.55× | 0.023 → 0.005 | 33.12 |
| 8 × 64 FP64 | 11.47 | 5.30 | 2.16× | 0.040 → 0.009 | 30.56 |
| 256 × 64 FP32 | 136.74 | 64.54 | 2.12× | 0.536 → 0.132 | 46.87 |
| 256 × 64 FP64 | 132.22 | 48.92 | 2.70× | 1.068 → 0.263 | 56.21 |
| 1024 × 128 FP32 | 670.70 | 295.73 | 2.27× | 4.228 → 1.050 | 392.06 |
| 1024 × 128 FP64 | 744.32 | 285.80 | 2.60× | 8.448 → 2.099 | 401.50 |
| 512 × 1024 FP32 | 1548.53 | 710.84 | 2.18× | 16.829 → 4.196 | 463.88 |
| 512 × 1024 FP64 | 1903.91 | 654.14 | 2.91× | 33.651 → 8.390 | 562.71 |

PyTorch led both widest cases and 256 × 64 FP32. With one worker it
led all sizes except 8 × 64. Gated DeltaNet at 256 tokens and width 64
on eight workers fell from 1.515 to 1.378 ms and from 1.92 to 0.93 MB.
The fastest of the four PyTorch solves took 0.683 ms. At 512 tokens and
width 8, GoAI fell from 0.246 to 0.211 ms against PyTorch at 0.834 ms.

Keep the new benchmark file on the 9109df44c baseline and this revision.
Build both with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn`
with and without `GOEXPERIMENT=simd`. From the repository root run
`python3 internal/benchcompare/l2_training_compare.py` with absolute paths
in order before, after, SIMD before, SIMD after. Eight alternating rounds
time eight calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-l2-training-20261231/timings.csv)

## Wide DeltaNet training on ARM64, 2026-12-31

After the division change, profiling Gated DeltaNet at 256 tokens and
width 64 identified the memory update and its adjoint as the main
arithmetic costs. A four-channel Go prototype allowed contraction of
a multiply and add across a required FP32 rounding step. The ARM64
kernel uses separate instructions for those operations. Four channels
share key and query loads, with independent FP64 dot products. During
backpropagation the kernel computes four key coordinates together and
adds their contributions in scalar order.

The FP32 path requires a key width of at least 16 and a value width
divisible by four and at least 32. The within-block gradient kernel
also requires key width divisible by four. All 20 fixture outputs and
input gradients matched the previous GoAI binary byte for byte. The
ARM64 test checks uneven time blocks, odd key widths and the first
token against a scalar run with one extra zero channel.

Median milliseconds for forward and all input gradients on eight
Apple M2 Pro workers, including query and key normalization. Dimensions
are tokens × key width × value width. PyTorch 2.12.1 uses the best median
of the full and three chunked CPU solves on the same fixtures.

| FP32 workload | GoAI before | GoAI after | Speedup | PyTorch |
|---|---:|---:|---:|---:|
| Plain 64 × 32 × 32 | 0.313 | 0.213 | 1.47× | 0.445 |
| Gated 64 × 32 × 32 | 0.358 | 0.207 | 1.73× | 0.476 |
| Plain 128 × 32 × 64 | 0.769 | 0.532 | 1.45× | 0.495 |
| Gated 128 × 32 × 64 | 1.011 | 0.579 | 1.75× | 0.553 |
| Plain 256 × 64 × 64 | 2.214 | 1.423 | 1.56× | 0.696 |
| Gated 256 × 64 × 64 | 2.745 | 1.524 | 1.80× | 0.761 |

With one worker these six cases improved 1.50–2.11× over GoAI and
PyTorch led all six. With eight workers GoAI led both 64-token cases
and PyTorch led both larger sizes. Gated 128-token allocations rose
from 0.469 to 0.496 MB. The smallest gated FP64 control, which uses
the scalar path, took about 9% longer on eight workers.

Build the nn test binaries from c8a998a83 and this revision with
Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn` with
and without `GOEXPERIMENT=simd`. From the repository root run
`GOAI_DELTA_CALLS=8 python3 internal/benchcompare/delta_training_compare.py`
with absolute paths in order before, after, SIMD before, SIMD after.
Eight rounds alternate implementation order at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-delta-neon-20261231/timings.csv)

## Broadcast division training on Apple M2 Pro, 2026-12-31

A CPU profile of Gated DeltaNet at 256 tokens and width 64 showed repeated
coordinate conversions while differentiating query and key normalization.
For contiguous FP32 or FP64 operands of matching type, division backward
now groups elements by their shared numerator or denominator. Each worker
owns disjoint gradient entries. Each sum keeps its original order, FP64
arithmetic and rounding on every store. Strided inputs and broadcasts with
gaps between shared axes retain the coordinate loop.

Median microseconds for FP32 forward and all input gradients with eight
workers, including tape construction, on the same M2 Pro CPU follow.
Row divisors have shape [rows, 1] and feature divisors have shape [1, width].
Delta dimensions are tokens × key width × value width.

| Workload | GoAI before | GoAI after | Speedup | PyTorch |
|---|---:|---:|---:|---:|
| Row 32 × 64 | 45.76 | 9.78 | 4.68× | 20.25 |
| Feature 32 × 64 | 44.37 | 7.85 | 5.65× | 18.99 |
| Row 256 × 64 | 334.94 | 50.23 | 6.67× | 28.38 |
| Feature 256 × 64 | 327.76 | 37.20 | 8.81× | 28.52 |
| Row 1024 × 256 | 5362.64 | 394.99 | 13.58× | 340.21 |
| Feature 1024 × 256 | 5302.91 | 351.23 | 15.10× | 319.22 |
| Gated DeltaNet 64 × 32 × 32 | 477.66 | 403.92 | 1.18× | 493.42 |
| Gated DeltaNet 128 × 32 × 64 | 1184.96 | 1040.02 | 1.14× | 555.18 |
| Gated DeltaNet 256 × 64 × 64 | 3505.11 | 2903.02 | 1.21× | 807.48 |
| Gated DeltaNet 512 × 8 × 8 | 409.84 | 267.46 | 1.53× | 947.49 |

PyTorch 2.12.1 used eager division and autograd with matching inputs and
cotangents. DeltaNet uses the fastest median of the four triangular solves
described below. PyTorch led on both larger division sizes and the two
wider value projections. With one worker GoAI division improved 5.57–9.38×
over the prior revision. Large division calls add about 0.2 KB of worker
overhead. At 256 × 64 × 64 the eight-worker DeltaNet allocation median rose
from 1.98 to 2.06 MB. All 20 plain and gated DeltaNet fixtures produced
byte-identical outputs and gradients against the previous GoAI binary.

To reproduce, keep the benchmark files on both revisions and restore the
production autograd files from ded550fdb for the baseline. Build each
with Go 1.27.5 using `CGO_ENABLED=0 go test -c -o /tmp/name ./nn` both
with default settings and with `GOEXPERIMENT=simd`. From the repository
root run `python3 internal/benchcompare/division_training_compare.py`
with absolute binary paths in order before, after, SIMD before, SIMD after.
Each of eight interleaved rounds reverses the previous order and times
eight calls per sample at one and eight workers.
[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-division-training-20261231/timings.csv)

## DeltaNet training on Apple M2 Pro, 2026-12-31

With eight workers, Gated DeltaNet forward and all five gradients at
512 tokens and width 8 fell from **24.43 to 0.57 ms** in FP64. Allocations
fell from 124.29 to 0.76 MB. The fastest of four eager PyTorch CPU
comparisons took 1.62 ms. At 256 tokens and width 64, FP32 GoAI fell
from 30.53 to 4.14 ms and PyTorch was faster at 0.91 ms.

The previous 256-token FP32 gated pilot counted over 74000 allocations.
Ordinary CPU and BLAS tapes now record one delta-rule operation after
normalizing queries and keys. Plain DeltaNet and Gated DeltaNet share the
same recurrence. Each value channel has an independent row of memory.
The gradient of that row can propagate backward using only the normalized
inputs, gates and output cotangent. It does not need the forward memory.

The kernel saves forward and backward states at up to seven boundaries
and replays each time block independently. The boundary count also caps
checkpoint storage at twice the size of the key matrix. Workers visit
value channels in order and round the write and prediction contributions
to the key gradient separately. This avoids dividing by a decay gate.
Single-token training, explicit routing, custom recorders and anomaly
detection retain the original graph.

| Variant | Tokens × key × value | Type | Prior GoAI ms | Updated GoAI ms | Best PyTorch ms |
|---|---|---|---:|---:|---:|
| Gated | 8 × 8 × 8 | FP32 | 0.128 | 0.024 | 0.510 |
| Plain | 64 × 32 × 32 | FP32 | 2.125 | 0.449 | 0.481 |
| Gated | 64 × 32 × 32 | FP32 | 2.853 | 0.490 | 0.540 |
| Gated | 128 × 32 × 64 | FP32 | 10.134 | 1.352 | 0.601 |
| Plain | 256 × 64 × 64 | FP32 | 23.157 | 3.412 | 0.802 |
| Gated | 256 × 64 × 64 | FP32 | 30.527 | 4.144 | 0.914 |
| Gated | 256 × 64 × 64 | FP64 | 35.714 | 4.455 | 1.309 |
| Plain | 512 × 8 × 8 | FP64 | 22.254 | 0.583 | 1.491 |
| Gated | 512 × 8 × 8 | FP64 | 24.427 | 0.571 | 1.617 |

Darwin arm64, Go 1.27.5 without CGO and PyTorch 2.12.1 eager CPU. The
table shows eight-worker medians. [All rounds](../internal/benchcompare/leadership/evidence/m2-delta-training-20261231/timings.csv)
cover one and eight workers, default and experimental SIMD GoAI, and
eight alternating rounds. Each sample uses two calls for the baseline
and eight for updated GoAI and PyTorch. PyTorch uses triangular solves
over the full sequence or blocks of 32, 64 or 128 tokens, capped at
the sequence length. The fixtures have bounded positive decay products.
Both libraries normalize the same inputs and propagate the same nonuniform
cotangents. The results exclude projection layers, optimizers and GPU
kernels. Python dispatch contributes to the short-case gap.

Outputs and all gradients matched the composite path bit for bit on
the 20 default CPU fixtures. Tests also cover reset gates, padding,
uneven block boundaries and both consuming and reusable tapes.

Copy `nn/delta_training_bench_test.go` to a checkout of `6b52ae042`.
Build both revisions with `CGO_ENABLED=0 go test -c ./nn` and repeat with
`GOEXPERIMENT=simd`. Run the [comparison driver](../internal/benchcompare/delta_training_compare.py)
from the updated repository root with absolute binary paths in default
before, default after, SIMD before, SIMD after order.

## Gated linear attention training on Apple M2 Pro, 2026-12-31

With eight workers, one FP32 gated linear attention head at 1024 tokens
and key and value width 8 fell from **39.88 to 0.218 ms** for forward and
all four gradients. Allocation fell from 285.12 to 0.171 MB per call.
The faster eager PyTorch implementation took 0.791 ms. At 256 tokens
and width 64, GoAI improved from 21.09 to 1.14 ms and PyTorch's dense
form still led at 0.298 ms.

The previous training graph sliced each input and built a state matrix
at every step. The 1024-token pilot counted over 185000 allocations
per call. Ordinary CPU and BLAS tapes now record one operation. Forward
and the value gradient process strips of eight columns, with the latter
running backward in time. Workers replay a single key row for the query,
key and gate gradients. Starting at 256 tokens, checkpoints spaced about
the square root of the sequence length apart bound per-worker history
to O(√L × value width). This avoids division by a gate, including at a
zero gate. The first gate remains unused.

Explicit routing, custom recorders, anomaly checks and single-token
training keep the original sequence of operations. The existing FP64
inference path remains separate. All 12 default CPU fixtures matched
the composite tape bit for bit for outputs and gradients in a separate
comparison. Tests cover padded views, partial blocks, a NaN in the
unused gate, nonuniform cotangents and finite differences.

| Tokens × key × value | Type | Prior GoAI ms | Updated GoAI ms | PyTorch dense ms | PyTorch prefix ms |
|---|---|---:|---:|---:|---:|
| 8 × 8 × 8 | FP64 | 0.0727 | 0.0061 | 0.1532 | 0.0731 |
| 64 × 32 × 32 | FP32 | 1.861 | 0.145 | 0.169 | 0.957 |
| 128 × 32 × 64 | FP32 | 6.180 | 0.327 | 0.187 | 1.572 |
| 256 × 64 × 64 | FP32 | 21.085 | 1.140 | 0.298 | 5.235 |
| 512 × 16 × 16 | FP64 | 28.554 | 0.265 | 0.516 | 1.016 |
| 1024 × 8 × 8 | FP32 | 39.881 | 0.218 | 0.791 | 0.850 |
| 1024 × 8 × 8 | FP64 | 58.811 | 0.222 | 1.527 | 0.877 |

M2 Pro, Darwin arm64, Go 1.27.5 without CGO and PyTorch 2.12.1 eager
CPU. The table shows eight-worker medians. The
[raw measurements](../internal/benchcompare/leadership/evidence/m2-gla-20261231/timings.csv)
cover one and eight workers, default and experimental SIMD GoAI, and
eight alternating rounds. Each sample uses two calls for the old binary
and eight for updated GoAI and PyTorch. Both PyTorch implementations
factor out cumulative gate products on identical positive, bounded
inputs. One uses causal matrix products and the other cumulative sums
of outer products. Python dispatch contributes to the short-case timing.
Only the attention operation and gradients are included. These timings
exclude projection layers, optimizers and specialized GPU kernels.

Copy `nn/gla_training_bench_test.go` to a checkout of `fe28166b7`.
Build both revisions with `CGO_ENABLED=0 go test -c ./nn` and repeat with
`GOEXPERIMENT=simd`. Run the [comparison driver](../internal/benchcompare/gla_training_compare.py)
from the updated repository root with absolute binary paths in default
before, default after, SIMD before, SIMD after order.

## Long-sequence RetNet training on Apple M2 Pro, 2026-12-31

FP32 retention for 4096 tokens at key and value width 16 fell from
**97.24 to 0.385 ms** for the forward pass and all three gradients on
eight workers. This was 253× faster than the previous GoAI kernel and
4.45× faster than the best of five eager PyTorch CPU implementations
on that fixture. At 1024 tokens and width 8 the respective speedups
were 100× and 13.25×. Shorter or wider heads favored PyTorch in several
cases, particularly on one worker.

The CPU profile concentrated in the backward pass over causal pairs.
For each time step the new path updates a state with the decayed previous
state plus the outer product of the current key and value. Multiplying
the query by that state yields the output. The query gradient uses the
same scan with permuted inputs. The key and value gradients use that scan
in reverse. All three gradients are independent and share a worker dispatch.

For fixed widths this makes training linear in sequence length. Each
worker maintains eight output columns in FP64, narrowing only on store.
At 512 × 64 × 64 the eight-worker pilot measured 750 µs with four-column
Go loops, 825 µs with eight-column Go loops and 362 µs with eight-column
ARM64 vectors. Partial columns and odd contraction widths use Go.

The scan runs for finite FP32 inputs with at least 128 tokens, positive
widths up to 4096 and a smaller width at most half the token count.
Other shapes, FP64 and nonfinite inputs keep the pairwise implementation.
Reassociation can change low bits. In a separate comparison the outputs
and gradients for all nine fixtures matched dense FP64 PyTorch rounded
to FP32. Tests include offset inputs, decay endpoints, finite differences
and scalar versus vector checks across time blocks.

| Tokens × key × value | Workers | Prior GoAI ms | Updated GoAI ms | Best PyTorch ms |
|---|---:|---:|---:|---:|
| 64 × 32 × 32 (control) | 8 | 0.184 | 0.157 | 0.054 |
| 128 × 64 × 64 | 8 | 0.531 | 0.168 | 0.063 |
| 512 × 64 × 64 | 8 | 6.620 | 0.369 | 0.383 |
| 1024 × 64 × 128 | 1 | 165.187 | 5.718 | 0.673 |
| 1024 × 64 × 128 | 8 | 40.582 | 1.249 | 1.233 |
| 2048 × 32 × 32 | 8 | 49.697 | 0.509 | 1.269 |
| 4096 × 16 × 16 | 1 | 401.141 | 0.800 | 1.069 |
| 4096 × 16 × 16 | 8 | 97.238 | 0.385 | 1.713 |
| 1024 × 8 × 8 | 8 | 3.908 | 0.039 | 0.516 |

M2 Pro, Darwin arm64, Go 1.27.5 without CGO and PyTorch 2.12.1 CPU.
The [raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-retention-20261231/timings.csv)
cover eight interleaved rounds reversing order each round. Each sample
uses two calls for the old binary, dense PyTorch and cumulative sums,
and eight for updated GoAI and chunked PyTorch. The table uses the
lowest PyTorch median across dense causal matrix products, chunked
matrix products at 32, 64 and 128 tokens, and scaled cumulative sums.
PyTorch masks and decay factors are precomputed outside the timer.
All variants use identical FP32 inputs, decay 0.96875 and nonuniform
cotangents. This is one retention head with autograd. Python dispatch
contributes to the small-head results. Model projections, optimizer
steps and GPU kernels are excluded.

Copy `autograd/retention_training_bench_test.go` to a checkout of
`ef8bc90e6`. Build both revisions with `CGO_ENABLED=0 go test -c ./autograd`
and also build the updated revision with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/retention_training_compare.py)
from the updated repository root with absolute binary paths in baseline,
updated and updated SIMD order.

## Mamba selective scan on Apple M2 Pro, 2026-12-31

With eight workers, a 256-token mixed-precision selective scan with
512 channels and 16 state entries per channel fell from **120.02 to
2.40 ms** for forward and all six gradients. Go allocations fell from
35.49 to 2.74 MB per call. The faster of the two vectorized PyTorch
CPU comparisons took 17.15 ms. The full mixed Mamba block at 128 tokens
and model width 64 fell from 16.82 to 2.34 ms. PyTorch took 16.37 ms
with eight workers and 6.25 ms with one.

A profile of `BenchmarkSelectiveTraining` showed tensor element access
and scalar exponentials in the mixed loop. The CPU scan now reads the
transition and skip separately from the token matrices. FP64 channel
parameters can accompany FP32 activations without widening all tokens.
When the token matrices themselves differ in type, the FP32 operands
are widened. Exact vector exponentials cover the ordinary ARM64 forward
path. The native FP64 SIMD path retains its existing implementation.

The mixed reverse scan previously kept two full time × channel × state
arrays. Each worker now stores one channel's history at a time and
accumulates private partials for the shared B and C gradients. Each
pooled workspace retains at most 8 MiB. The reduction and rounding order
can change mixed gradients in their low bits. In an eight-worker comparison
of all 14 default fixtures, forward results and uniform-type gradients
matched the parent bits. The largest absolute difference from the widened
PyTorch scan on the mixed 256 × 512 × 16 fixture fell from 1.97e−6 to
2.38e−7. Tests compare against the scalar reference and a separate serial
adjoint with and without the skip input.

| Training workload | Prior GoAI ms | Updated GoAI ms | PyTorch native ms | PyTorch widened scan ms |
|---|---:|---:|---:|---:|
| Mixed scan 32 × 64 × 8 | 1.025 | 0.165 | 0.455 | 0.445 |
| Mixed scan 128 × 256 × 16 | 29.93 | 0.83 | 3.48 | 3.43 |
| Mixed scan 256 × 512 × 16 | 120.02 | 2.40 | 17.21 | 17.15 |
| FP32 scan 256 × 512 × 16 | 5.53 | 2.34 | 7.53 | 17.12 |
| FP64 scan 256 × 512 × 16 | 5.32 | 2.74 | 16.96 | 16.94 |
| Mixed scan 256 × 128 × 64 | 114.45 | 2.30 | 15.73 | 15.56 |
| Mixed Mamba block | 16.82 | 2.34 | 16.57 | 16.37 |
| FP32 Mamba block | 2.73 | 2.26 | 15.61 | 16.35 |

Darwin arm64, Go 1.27.5 without CGO, PyTorch 2.12.1 eager CPU. The table
uses eight workers and the median of eight alternating rounds with three
calls per sample. [All rounds](../internal/benchcompare/leadership/evidence/m2-mamba-scan-20261231/timings.csv)
include single-worker measurements and experimental SIMD, where FP64
256 × 512 × 16 slowed from 2.66 to 2.76 ms at eight workers.

Mixed cases use FP64 transition and skip parameters with FP32 token
matrices. The block includes input and output projections, causal
depthwise convolution, step-size and state projections, the scan,
SiLU gating and gradients for the input and every parameter. It excludes
optimizer updates. PyTorch computes the recurrence with cumulative sums
on the same bounded inputs, using 32-token chunks for the full block
and either native type promotion or FP64 scan intermediates. These are
CPU timings for those implementations and do not cover GPU Mamba kernels.

Copy `autograd/ssm_training_bench_test.go` to a checkout of `db8fa96d8`.
Build both revisions with `CGO_ENABLED=0 go test -c ./autograd` and
repeat with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/ssm_training_compare.py)
from the updated repository root with absolute paths in default before,
default after, SIMD before, SIMD after order.

## Batched RWKV exponentials on Apple M2 Pro, 2026-12-31

The 512-token, 1024-channel RWKV-4 WKV forward and all four gradients
fell from **6.43 to 2.49 ms** in FP32 on eight workers. FP64 fell from
7.53 to 2.96 ms. The faster of two eager PyTorch cumulative-sum
implementations took 5.48 and 7.45 ms respectively. The 127 × 131 FP32
case improved from 0.270 to 0.148 ms after lowering the batching threshold.

The CPU profile identified scalar exponentials and strided channel
access. The running maximum depends on the keys and decay alone, so the
scan can prepare exponential arguments before updating its numerator
and denominator. One weight in each finite pair is exactly one. The
other is the exponential of the negative absolute difference. Starting
at eight tokens, ARM64 evaluates those exponentials in batches. The
forward pass handles the initial −1e38 state separately, then advances
in strips of up to 32 tokens and 16 channels. The existing native FP64
SIMD forward path keeps its lane grouping. Exceptional strips replay
the original scan from the start of the affected channels.

Backward groups eight adjacent channels when the layer has at least
128 channels and the sequence has 8–1024 tokens. It writes gradients
into the private key and value columns after their last read. A six-round
threshold sweep favored single-channel scratch for 2048 × 128. At
512 × 1024 the eight-worker FP32 allocation median grew from 6.38 to
6.50 MB. Forward and gradient tensors matched the prior implementation
bit for bit on all 16 fixtures in default and SIMD builds.

| Tokens × channels | Activation / parameter | Workers | Prior GoAI ms | Updated GoAI ms | PyTorch native ms | PyTorch widened ms |
|---|---|---:|---:|---:|---:|---:|
| 7 × 32 | FP32 / FP64 | 1 | 0.0199 | 0.0210 | 0.1248 | 0.1212 |
| 8 × 32 | FP32 / FP64 | 1 | 0.0195 | 0.0115 | 0.1171 | 0.1174 |
| 2048 × 128 | FP32 / FP32 | 1 | 16.301 | 5.975 | 3.387 | 7.537 |
| 512 × 1024 | FP32 / FP32 | 1 | 36.247 | 11.344 | 15.989 | 23.116 |
| 512 × 1024 | FP32 / FP32 | 8 | 6.426 | 2.490 | 5.484 | 7.934 |
| 512 × 1024 | FP64 / FP64 | 8 | 7.532 | 2.964 | 7.486 | 7.453 |
| 2048 × 16 | FP32 / FP64 | 8 | 0.546 | 0.441 | 0.857 | 0.840 |

Darwin arm64, Go 1.27.5 without CGO, PyTorch 2.12.1 CPU. The
[raw data](../internal/benchcompare/leadership/evidence/m2-wide-wkv-20261231/timings.csv)
cover eight interleaved rounds reversing order each round, eight calls
per sample. PyTorch uses native type promotion or explicit FP64
intermediates on the same bounded inputs and nonuniform cotangents.
The comparison covers the WKV operation with autograd. Python dispatch
contributes to the gap at eight tokens. The seven-token control slowed
by roughly 5% on one worker. These figures exclude the rest of the
model, optimizer and specialized GPU kernels.

Copy `autograd/wkv_training_bench_test.go` to a checkout of `6d51901e8`.
Build both revisions with `CGO_ENABLED=0 go test -c ./autograd` and
repeat with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/wkv_training_compare.py)
with absolute binary paths in default before, default after, SIMD after,
SIMD before order.

## Mixed RWKV training on Apple M2 Pro, 2026-12-31

On eight workers, a 2048-token, 16-channel RWKV-4 weighted key-value
(WKV) forward pass and all four gradients fell from **747.40 to 0.53 ms**
for FP32 keys and values with FP64 decay and bonus. That is a 1411×
speedup over the former GoAI mixed loop. The faster of the two vectorized
PyTorch measurements was 0.83 ms, a **1.56×** advantage for GoAI.
On one worker, PyTorch won the same case at 0.76 versus 1.97 ms.

The previous mixed backward pass visited every causal pair. A profile of
`BenchmarkWKVTraining` showed substantial time computing tensor offsets
and reading and writing gradient elements. Ordinary mixed FP32 and FP64
inputs now share the linear recurrence used for uniform dtypes. The reverse
scan reuses the exponential weights and changes of scale from the prefix
scan. Workers claim adjacent channels on wide inputs. The typed forward
scan groups up to 16 channels and skips exponentials of zero.

Mixed gradients now round once per output, so they can differ from the
old per-addition FP32 rounding. Tests check all 14 mixed dtype combinations
against explicit causal sums, including independent key, value, decay
and bonus gradients. For the 2048 × 16 case the maximum absolute difference
from the FP64-intermediate PyTorch computation across the output and all
gradients was 7.8e−13, down from 1.7e−6. Uniform dtype results matched the
prior GoAI bits on the measured fixtures. Exceptional mixed inputs retain
the quadratic loop. The linear path bounds absolute keys, bonuses and
sequence length times absolute decay at 65536, and values and cotangents
at the maximum finite FP32 magnitude.

| Tokens × channels | Activations / parameters | Prior GoAI ms | Updated GoAI ms | PyTorch native ms | PyTorch widened ms |
|---|---|---:|---:|---:|---:|
| 64 × 32 | FP32 / FP64 | 1.52 | 0.113 | 0.141 | 0.139 |
| 256 × 32 | FP32 / FP64 | 22.93 | 0.189 | 0.305 | 0.294 |
| 512 × 32 | FP32 / FP64 | 91.28 | 0.282 | 0.474 | 0.465 |
| 1024 × 16 | FP32 / FP64 | 186.57 | 0.287 | 0.452 | 0.444 |
| 2048 × 16 | FP32 / FP64 | 747.40 | 0.530 | 0.897 | 0.826 |
| 256 × 32 | FP64 / FP32 | 23.84 | 0.209 | 0.291 | 0.289 |
| 512 × 1024 | FP32 / FP32 | 10.68 | 6.740 | 5.354 | 7.788 |
| 512 × 1024 | FP64 / FP64 | 11.76 | 7.852 | 7.299 | 7.327 |

Darwin arm64, Go 1.27.5 without CGO, PyTorch 2.12.1 eager CPU. The table
uses eight workers and medians over eight alternating rounds. The
[raw data](../internal/benchcompare/leadership/evidence/m2-wkv-training-20261231/timings.csv)
also include one worker, experimental SIMD and Go allocations. The mixed
2048 × 16 case allocated 0.56 MB per call versus 0.43 MB before, reflecting
parallel scan scratch. Each sample uses two calls for the old binary and
eight for the updated binaries and PyTorch. PyTorch uses cumulative sums
of exponentials on the same bounded inputs with native type promotion
or explicit FP64 intermediates. Exponents stay below 46 in these fixtures.
GoAI rescales by a running maximum. This compares WKV training operations,
excluding other model layers, optimizer steps and specialized GPU kernels.

Copy `autograd/wkv_training_bench_test.go` into a checkout of `35898e091`.
Build both revisions with `CGO_ENABLED=0 go test -c ./autograd` and also
build the updated revision with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/wkv_training_compare.py)
from the updated repository root with absolute binary paths in baseline,
updated and updated SIMD order.

## One-pass distillation on Apple M2 Pro, 2026-12-31

For a frozen teacher and 256 × 50000 padded FP32 logits, loss and student
gradient took **44.87 ms before, 30.56 ms on the updated tape and 23.27 ms
with the one-pass helper**. Allocations fell from 264.04 MB to 54.42 MB
and 52.81 MB respectively. Eager PyTorch took 25.13 ms with autograd
and 22.74 ms with an explicit derivative.

Use `nn.DistillLossAndGrad` when distillation is the terminal objective.
It returns detached loss and gradient tensors and leaves the caller's tape
untouched. Given student logits recorded on the tape, the training step
can propagate that gradient directly to the student parameters.

```go
loss, seed, err := nn.DistillLossAndGrad(tape.Context(), logits, teacher, 2)
if err != nil {
    return nil, err
}
if err = tape.BackwardOnceGrad(logits, seed, student.Params()); err != nil {
    return nil, err
}
return loss, nil
```

For combined objectives or a scaled loss seed, keep using `nn.DistillLoss`.
The regular backward pass now normalizes each pair of exponentials as
it computes the gradient and reuses bounded worker buffers. Both paths
can read offset rows directly when vocabulary entries are consecutive.
The new helper writes the unit-seeded gradient before the KL calculation
overwrites the student probabilities. This avoids computing both softmax
rows again. It uses the CPU kernel for matching host FP32 logits and
ARM64 FP64 logits on CPU or BLAS. Explicit routing and other cases use
a private tape.

| Shape and layout | Prior tape, ms | Updated tape, ms | One pass, ms | PyTorch autograd, ms | PyTorch direct, ms |
|---|---:|---:|---:|---:|---:|
| FP32 128 × 8192 | 3.37 | 3.11 | 2.33 | 2.81 | 2.45 |
| FP32 256 × 50000 | 31.58 | 29.52 | 21.18 | 24.43 | 22.81 |
| FP64 128 × 8192 | 3.35 | 3.07 | 2.33 | 4.74 | 4.39 |
| FP64 64 × 32768 | 6.73 | 6.15 | 4.42 | 8.91 | 8.45 |
| Padded FP32 128 × 8192 | 4.72 | 3.24 | 2.30 | 2.61 | 2.38 |
| Padded FP32 256 × 50000 | 44.87 | 30.56 | 23.27 | 25.13 | 22.74 |

M2 Pro, Darwin arm64, Go 1.27.5 without CGO, PyTorch 2.12.1 eager CPU,
eight workers. [Repeat medians](../internal/benchcompare/leadership/evidence/m2-distill-gradient-20261231/timings.csv)
cover eight alternating rounds of four calls per sample with temperature
2, identical logits and 64 extra columns per padded row. Timing excludes
model evaluation and optimizer updates. PyTorch uses native KL and
log-softmax with either autograd or the analytic student gradient.
Both runs overlapped other CPU work. Small differences are inconclusive.
The [first run](../internal/benchcompare/leadership/evidence/m2-distill-gradient-20261231/contended.csv)
had a 5% slowdown on the updated dense 128 × 8192 FP32 tape. The repeat
had up to 15% slower dense tape medians in the experimental SIMD build.
The one-pass helper improved over the prior tape in all measured cases
in both builds and runs.

For reproduction copy `nn/distill_training_bench_test.go` to a checkout of
`40da955d9`. Build both revisions with `CGO_ENABLED=0 go test -c ./nn`
and repeat with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/distill_gradient_compare.py)
from the updated repository root with absolute binary paths in default
before, default after, SIMD before, SIMD after order.

## Distillation logarithms on Apple M2 Pro, 2026-12-31

With eight workers, the FP64 temperature-scaled loss and student gradient
for 64 × 32768 logits fell from **9.73 to 4.69 ms**. PyTorch took 6.37 ms.
FP32 generalized distillation at 64 × 128256 fell from 48.95 to 30.67 ms,
with PyTorch faster at 20.31 ms.

A profile of `BenchmarkBLASGKD/64x128256` put `math.log` first among
arithmetic costs. For 65536 positive FP32 values on one worker, a pilot
measured 328 µs with the baseline, 210 µs with scalar exponent extraction
and 121 µs with ARM64 vectors. The vector implementation widens FP32 to
FP64, reduces two positive normal FP64 values at once and follows the
fused operations in Go 1.27.5 ARM64 `math.log`. At the first exceptional
pair the remaining elements go through `math.Log`. Short slices and other
architectures use the scalar implementation. The optional native FP32
SIMD logarithm keeps its existing path.

Standard distillation now reuses two probability rows per worker.
The ARM64 kernel transforms the student row in place and keeps 512
teacher logarithms at a time for the ordered KL sum. Forward and
backward softmax can scale wide rows by the exact reciprocal of a
power-of-two temperature. Tests compare output bits at exponent
boundaries, for random values, in-place writes, exceptional inputs,
underflow and partial tiles.

| Loss and student gradient | Shape | Default before → after, ms | SIMD before → after, ms | PyTorch, ms |
|---|---|---:|---:|---:|
| FP32 KL | 128 × 8192 | 3.58 → 2.47 | 3.85 → 2.76 | 1.86 |
| FP32 KL | 256 × 50000 | 37.73 → 24.40 | 41.49 → 27.88 | 16.87 |
| FP64 KL | 128 × 8192 | 5.29 → 2.61 | 5.61 → 2.76 | 3.44 |
| FP64 KL | 64 × 32768 | 9.73 → 4.69 | 9.95 → 5.00 | 6.37 |
| FP32 generalized | 128 × 8192 | 7.09 → 4.78 | 4.00 → 3.87 | 3.25 |
| FP32 generalized | 64 × 128256 | 48.95 → 30.67 | 24.72 → 24.72 | 20.31 |

Darwin arm64, Go 1.27.5 without CGO and PyTorch 2.12.1 eager CPU.
Medians of eight rounds reversing implementation order each round.
Four training calls per sample with the same logits, frozen teacher,
temperature 2 for KL and mixture weight 0.5 for generalized distillation.
No model forward or optimizer step is included. PyTorch uses native
log-softmax and KL divergence or the explicit mixture objective.
The [raw measurements](../internal/benchcompare/leadership/evidence/m2-distillation-log-20261231/timings.csv)
also include 32-call standalone logarithm samples at one and eight workers.
For 1048576 FP32 values with eight workers GoAI took 0.45 ms versus
0.28 ms in PyTorch. For FP64 it took 0.46 versus 0.64 ms.

Copy `backend/cpu/log_training_bench_test.go` and
`nn/distill_training_bench_test.go` to a checkout of `d4fab0f35`.
Build both revisions with `CGO_ENABLED=0 go test -c` for `./backend/cpu`
and `./nn`, then repeat `./nn` with `GOEXPERIMENT=simd`. Run the
[comparison driver](../internal/benchcompare/distillation_log_compare.py)
from the updated repository root with absolute binary paths in CPU,
nn and SIMD nn order, each before then after.

## Preference training with padded logits and BLAS, 2026-12-31

For 64 tokens and 128256 vocabulary entries, padded CPU GRPO fell
from **33.27 to 5.92 ms** and from 459.82 to 32.84 MB allocated per call.
The same loss on dense logits with a BLAS context fell from 28.71 to
5.92 ms. PyTorch log-softmax and gather took 3.47 ms for the padded view
and 3.23 ms for dense logits.

The registered BLAS backend delegates these operations to CPU. It now
uses the fused token scorer and generalized distillation loss on ordinary
tapes. Padded rows with consecutive vocabulary entries stream directly
from the view. The gradient stays dense. Explicit routing, anomaly
detection, custom recorders and transposed vocabulary lanes keep the
individual operations. On ARM64 the vector scan records the first maximum
for the backward correction when the row consists of complete 128-element
blocks. NaNs and zero maxima keep the original comparison rules.

| FP32 workload | Shape | Default before → after, ms | SIMD before → after, ms | PyTorch, ms |
|---|---|---:|---:|---:|
| Padded CPU scoring | 128 × 32000 | 9.02 → 1.07 | 4.46 → 1.07 | 0.87 |
| Padded CPU GRPO | 32 × 4096 | 1.28 → 0.23 | 1.20 → 0.33 | 0.31 |
| Padded CPU GRPO | 64 × 128256 | 33.27 → 5.92 | 25.13 → 5.87 | 3.47 |
| Dense CPU GRPO | 64 × 128256 | 8.37 → 5.93 | 6.30 → 5.89 | 3.23 |
| Dense BLAS GRPO | 64 × 128256 | 28.71 → 5.92 | 21.49 → 5.88 | 3.23 |
| BLAS generalized distillation | 64 × 128256 | 128.13 → 46.74 | 103.62 → 24.36 | 19.56 |

M2 Pro, Darwin arm64, Go 1.27.5 with the blas tag, eight workers,
PyTorch 2.12.1 eager CPU. Medians of eight interleaved rounds reversing
order each round, four timed calls per sample. Both libraries use the
same logits, targets and row pitch, including 64 extra FP32 elements per
padded row. GRPO includes scoring, loss and policy-logit gradient. The
distillation fixture includes both softmaxes and the student gradient
with a fixed teacher and mixture weight 0.5. Model and optimizer steps
are excluded. PyTorch uses native math. The GoAI SIMD build uses its
native exponential and logarithm paths.

[Raw rounds](../internal/benchcompare/leadership/evidence/m2-preference-20261231/timings.csv)
also include nonuniform cotangents, Go allocations and PyTorch unreduced
cross-entropy. For the baseline copy the updated nn test files
`logprobs_training_bench_test.go`, `gkd_training_bench_test.go`,
`logprobs_fused_test.go`, `gkd_fused_test.go` and `preference_blas_test.go`
into a checkout of `d68c0f7a9`. Build both revisions with
`go test -c -tags=blas ./nn` and repeat with `GOEXPERIMENT=simd`.
Run the [comparison driver](../internal/benchcompare/preference_compare.py)
from the updated repository root with absolute binary paths in default
before, default after, SIMD before, SIMD after order.

## Language loss and softmax on Apple M2 Pro, 2026-12-31

With eight workers, FP32 cross-entropy and its logit gradient for
8 × 8192 logits fell from **189 to 153 µs**. Eager PyTorch took 187 µs.
At 8 × 128256 the same operation fell from 1198 to 883 µs and PyTorch
took 493 µs. The eight-token training fixture including row selection,
projection and both matrix gradients improved only 3% on eight workers.

The profile of `BenchmarkProjectedLoss/n2048-k8-tiedfalse-frozenfalse/select`
included the ordered exponential sum. Both the loss and its gradient
scan for the maximum before that sum. The CPU kernels now share the ARM64
vector maximum with softmax, including intra-row chunks. They preserve
the first signed zero on ties and skip NaNs. The gradient skips clearing
scratch that the exponential pass fully overwrites. When the retained
count is a power of two, multiplying by its exact reciprocal replaces
the final division. The probability division and order of operations
stay intact. Other counts still use division.

| Operation | Workers | Prior GoAI µs | Updated GoAI µs | PyTorch µs |
|---|---:|---:|---:|---:|
| FP32 loss and gradient 16 × 32768 | 1 | 3033 | 1839 | 1228 |
| FP32 loss and gradient 16 × 32768 | 8 | 684 | 513 | 343 |
| FP32 smoothed loss and gradient 8 × 8192 | 8 | 207 | 165 | 287 |
| FP64 loss and gradient 8 × 128256 | 1 | 6815 | 3897 | 6775 |
| FP64 loss and gradient 8 × 128256 | 8 | 1272 | 855 | 1079 |
| FP32 softmax 16 × 32768 | 8 | 460 | 332 | 130 |
| FP64 softmax 16 × 32768 | 1 | 1624 | 1110 | 1893 |
| FP32 trainable head, 8 of 2048 | 8 | 836 | 810 | 520 |
| FP32 frozen tied head, 16 of 512 | 1 | 1553 | 1253 | 457 |

M2 Pro, Darwin arm64, Go 1.27.5 without CGO, PyTorch 2.12.1 CPU.
The table reports [repeat medians](../internal/benchcompare/leadership/evidence/m2-language-loss-20261231/timings.csv)
from eight alternating rounds of ten operations. The
[first run](../internal/benchcompare/leadership/evidence/m2-language-loss-20261231/background.csv)
used the same protocol. A macOS background task occupied about one core
during both runs, so small differences have limited precision. GoAI uses
FP64 intermediates for both input types. PyTorch uses native math and
autograd, while GoAI invokes explicit forward and backward kernels in
the standalone loss benchmark. Smoothed cases use 0.1 label smoothing.
The projected fixtures use autograd in both libraries.

Copy `backend/cpu/language_loss_bench_test.go` to a checkout of
`87d9792ca`. Build both revisions with `CGO_ENABLED=0 go test -c`
for each of `./backend/cpu` and `./nn`. Run the
[comparison driver](../internal/benchcompare/language_loss_compare.py)
from the updated repository root with absolute binary paths in CPU before,
CPU after, nn before, nn after order.

## Short weight gradients on ARM64, 2026-12-31

With eight supervised tokens out of 2048, the default CPU projection,
cross entropy and backward pass fell from **1.81 to 1.29 ms** on eight
workers. Eager PyTorch took 0.75 ms. Both paths select supervised rows
before the width-128, vocabulary-8192 trainable projection.

A CPU profile of `BenchmarkHeadGradient/128x4x8192` identified
`gemmF32Band` as the largest arithmetic cost. This gradient is Xᵀ dY,
or dYᵀ X with tied weights. A scalar Go loop computing one output at a
time took 876 µs in an eight-worker pilot on the four-token case.
The ARM64 kernel instead reads four left and eight right values per
feature, accumulates 32 ordered FP64 sums in registers and narrows each
once. This avoids an 8 MiB scratch matrix for the four-token case.
Pooling already amortized much of that allocation. Measured eight-worker
allocations went from 5.46 to 4.19 MB per call, including the result.

The default FP32 kernel requires a transposed left matrix, an ordinary
right matrix, at least 32 rows, 64 columns and 65536 output elements,
and complete 4 × 8 tiles.
Inputs with non-finite elements retain the existing fallback. The pilot
lost on some longer reductions, so dispatch stops at eight tokens, or
twelve for at least 4096 columns. The experimental SIMD path is unchanged.

| Operation (M × K × N) | Workers | Prior GoAI µs | Updated GoAI µs | PyTorch µs |
|---|---:|---:|---:|---:|
| Untied 128 × 4 × 8192 | 1 | 1660.89 | 344.94 | 87.04 |
| Untied 128 × 4 × 8192 | 8 | 660.98 | 266.76 | 92.91 |
| Tied 8192 × 4 × 128 | 1 | 819.52 | 347.16 | 36.27 |
| Tied 8192 × 4 × 128 | 8 | 440.36 | 269.74 | 38.13 |
| Untied 128 × 12 × 8192 | 8 | 602.05 | 387.19 | 116.38 |
| Untied 128 × 16 × 8192 (control) | 8 | 570.63 | 623.13 | 131.93 |
| Untied loss, 8 of 2048 | 1 | 2725.64 | 2038.91 | 501.81 |
| Untied loss, 8 of 2048 | 8 | 1813.25 | 1290.42 | 747.72 |

M2 Pro, Darwin arm64, Go 1.27.5, CGO disabled, PyTorch 2.12.1 CPU.
Medians of eight interleaved rounds of ten operations with alternating
order. Identical FP32 inputs and requested thread counts, native PyTorch
accumulation and allocation policies. All 13 measured shapes entering
the new path improved at both worker counts. Unchanged controls include
a 9% slowdown in the table on this shared host. PyTorch remained faster
for every measured weight gradient.

[Raw timings and allocations](../internal/benchcompare/leadership/evidence/m2-head-gradient-20261231/timings.csv)
include hidden gradients and longer reductions as controls. To reproduce,
copy the updated `backend/cpu/logit_gradient_bench_test.go` into a checkout
of `28b8f9dc4`. Build both revisions with `CGO_ENABLED=0 go test -c`
for each of `./backend/cpu` and `./nn`. Run
[the comparison driver](../internal/benchcompare/logit_gradient_compare.py)
from the updated repository root with absolute binary paths in CPU before,
CPU after, nn before, nn after order.

## Short vocabulary gradients on Apple M2 Pro, 2026-12-31

For masked language-model training, the hidden gradient multiplies a short
matrix of logit gradients by the transposed output weights. A CPU profile
of `BenchmarkProjectedLoss/n512-k16-tiedfalse-frozenfalse/select` identified
`portableCheckpointFourRows` in that reduction. Packing the entire vocabulary
would scale scratch with vocabulary size. A sweep of 64, 128, 256 and 512
features per panel favored 512 for the 16–32 row cases. On physical M2
machines the default CPU path now saves and restores FP64 tiles between
panels, visits features in order and rounds once to FP32. Each worker uses
at most 288 KiB of panel and tile data plus alignment and short-row padding.
NaNs trigger ordinary replay to preserve payloads.

The dispatch covers 12–32 rows (8–32 with one worker), reductions of at
least 2048 features and 128–8160 output columns in multiples of 32. For
tied weights the gradient has vocabulary rows and a short reduction. The
existing row kernel now also handles two through seven supervised tokens.
A trial extending this to untied weights slowed some shapes, so those keep
the existing implementation. The one-token case also stays unchanged.

| Operation (M × K × N) | Workers | Prior GoAI | Updated GoAI | PyTorch |
|---|---:|---:|---:|---:|
| Hidden 32 × 8192 × 128 | 1 | 3813.39 | 630.60 | 123.30 |
| Hidden 32 × 8192 × 128 | 8 | 922.05 | 384.93 | 135.81 |
| Hidden 16 × 128256 × 128 | 8 | 7726.11 | 3112.47 | 2510.71 |
| Hidden 16 × 32768 × 512 | 8 | 7401.58 | 4094.54 | 4406.96 |
| Hidden 8 × 8192 × 128 (control) | 8 | 268.34 | 311.06 | 112.24 |
| Tied weight 8192 × 4 × 128 | 1 | 1543.67 | 831.32 | 36.70 |
| Tied weight 8192 × 4 × 128 | 8 | 673.76 | 464.21 | 42.80 |
| Untied loss, 16 of 512 | 1 | 4415.69 | 3015.99 | 636.64 |
| Untied loss, 16 of 512 | 8 | 1737.74 | 1501.59 | 833.98 |
| Untied loss, 8 of 2048 (control) | 8 | 1604.31 | 1634.84 | 789.72 |

The 16-token loss improved 1.46× with one worker and 1.16× with eight.
PyTorch remained faster on the full loss. The shared machine had intermittent
compiler activity and unchanged controls varied by up to 16% in the table.
In a [separate run under heavy contention](../internal/benchcompare/leadership/evidence/m2-logit-gradient-20261231/contended.csv)
the eight-worker 16-token loss regressed from 2877 to 3162 µs and the
16 × 32768 × 512 hidden gradient took 4688 µs versus 4343 µs in PyTorch.
Small differences across libraries are inconclusive.

Measured on Darwin arm64 with Go 1.27.5, CGO disabled and eager PyTorch
2.12.1 CPU. Times are medians in microseconds over eight alternating rounds
of ten operations. Inputs, layouts and requested thread counts match.
PyTorch uses native FP32 math and its own threading and allocation policies.
The Go tests compare output bits against the ordered CPU implementation.
The loss includes selection, projection, cross entropy and backward for
a trainable head of width 128 and vocabulary 8192. Both libraries select
supervised rows before projection.

[All rounds including controls and Go allocation counts](../internal/benchcompare/leadership/evidence/m2-logit-gradient-20261231/timings.csv)
come from [the comparison driver](../internal/benchcompare/logit_gradient_compare.py).
Build `CGO_ENABLED=0 go test -c` for `./backend/cpu` and `./nn` at
`812a4d4c4` with `backend/cpu/logit_gradient_bench_test.go` copied in, then
at the updated revision. From the repository root pass the four absolute
binary paths in CPU before, CPU after, nn before, nn after order.

## Supervised vocabulary rows on Apple M2 Pro, 2026-12-31

For eight supervised tokens out of 2048, the FP32 projection, cross entropy
and both gradients fell from **36.59 to 1.40 ms** on the default CPU
backend. Allocations fell from 275.56 to 5.91 MB. Accelerate took 0.76 ms.
Eager PyTorch took 23.89 ms with dense masking and 0.64 ms when it also
selected the hidden rows before projection.

Use `nn.LinearCrossEntropy` with a [width,vocab] matrix, or
`nn.TiedCrossEntropy` with the original [vocab,width] embedding.
Pass targets aligned to the prediction rows. For example, with prompt
and padding labels set to −100, the training loss for a GPT is

```go
hidden, err := model.ForwardHidden(ctx, tokens)
if err != nil {
    return nil, err
}
return nn.LinearCrossEntropy(ctx, hidden, model.Head, targets, nn.WithIgnoreIndex(-100))
```

The transformer still processes the entire prompt. Only supervised rows
need vocabulary scores. The gradient scatters back to the full hidden shape.
The helpers retain per-token output shape for unreduced losses. Custom
recorders, anomaly checks and explicit routing keep dense projection.

### Median milliseconds per forward and backward pass

| Workload | GoAI before | GoAI after | PyTorch with selection |
| --- | ---: | ---: | ---: |
| FP64 DiffusionLM, 8 of 128 masked | 5.857 | 3.357 | 2.490 |
| FP64 DiffusionLM, all 128 masked | 7.810 | 6.582 | 4.443 |
| FP64 Coconut, stage 0 | 6.328 | 3.425 | 2.592 |
| FP64 Coconut, stage 1 | 8.110 | 4.978 | 4.096 |
| FP32 frozen head, 1 of 2048, CPU | 33.461 | 0.361 | 0.206 |
| FP32 frozen head, 1 of 2048, Accelerate | 9.730 | 0.189 | 0.206 |
| FP32 trainable head, 8 of 2048, CPU | 36.590 | 1.401 | 0.640 |
| FP32 trainable head, 8 of 2048, Accelerate | 16.568 | 0.760 | 0.640 |

[Full results, model geometry, controls and raw samples](../internal/benchcompare/leadership/evidence/m2-supervised-20261231/README.md)

Go 1.27.5 and PyTorch 2.12.1 used eight workers or intra-op threads,
eight interleaved rounds and six timed passes per sample. Model rows
include the full transformer block. Head rows start at the hidden states.
With all 512 rows supervised, the default CPU control took 7.8% longer
in the short trials and 1.0% less time in a follow-up with 64 iterations
per sample. PyTorch with selection led on all full models and most head cases.

All five model losses and parameter gradients matched the previous GoAI
implementation bit for bit. Absolute differences from PyTorch were below
2.2e-15. All eight default CPU head fixtures matched dense GoAI exactly.
The single-token Accelerate case differed by at most 7.23e-7 from dense
Accelerate. Changing matrix shapes can change native kernel rounding.

### Reproducing the supervised comparison

Set `BASE` to an unmodified checkout of `00eac12aa`. Run from the
candidate root on macOS with PyTorch installed.

```sh
tmp=$(mktemp -d)
bench=nlp/supervised_training_bench_test.go
echo "{\"Replace\":{\"$BASE/$bench\":\"$PWD/$bench\"}}" > "$tmp/old.json"
(cd "$BASE" && CGO_ENABLED=0 go test -c -overlay="$tmp/old.json" -o "$tmp/old" ./nlp)
CGO_ENABLED=0 go test -c -o "$tmp/new" ./nlp
CGO_ENABLED=0 go test -c -o "$tmp/cpu" ./nn
CGO_ENABLED=1 go test -tags blas -c -o "$tmp/blas" ./nn
python3 internal/benchcompare/supervised_compare.py "$tmp/old" "$tmp/new" "$tmp/cpu" "$tmp/blas"
```

## Direct tied vocabulary projection on Apple M2 Pro, 2026-12-31

For a 32768 × 512 table and 16 tokens, a full FP32 lookup, projection,
cross entropy and backward pass fell from **28.30 to 12.10 ms** on the
default CPU backend. Go allocations fell from 268.70 to 72.67 MB per pass.
The direct Accelerate path took 8.98 ms and eager PyTorch took 8.19 ms.

`nn.TiedProjection(ctx, hidden, table)` takes the same table as the token
lookup. Given logits Y = X Wᵀ and upstream gradient G, the backward pass
computes G W and Gᵀ X. This writes the weight gradient directly in the
embedding layout. Consuming backward walks can accumulate the lookup
gradient into that private result. The M2 kernel assigns contiguous output
rows to workers for short contractions and pads partial prompt tiles.

Recorded Gemma and Gemma 2 forwards use the live embedding. The former
inference cache detached the output projection from the trainable table.
Finite differences on an unseen token and a repeated prompt token check
both gradient paths. Call `RefreshTiedHead` after updating weights before
using cached inference. The comparisons below use a correctly differentiated
explicit transpose as the baseline. They exclude optimizer updates.

### Median milliseconds per tied embedding step

| Backend | Table and tokens | Previous explicit | Current explicit | Direct | PyTorch | Previous / direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8192 × 256, 8 | 3.732 | 3.205 | 1.903 | 1.326 | 1.96× |
| Accelerate | 8192 × 256, 8 | 2.499 | 2.455 | 1.349 | 1.326 | 1.85× |
| CPU | 32768 × 512, 16 | 28.303 | 26.964 | 12.100 | 8.190 | 2.34× |
| Accelerate | 32768 × 512, 16 | 18.205 | 18.143 | 8.976 | 8.190 | 2.03× |

[Interleaved release comparison and allocation samples](../internal/benchcompare/leadership/evidence/m2-tied-projection-20261231/timings.csv)

Go 1.27.5 darwin/arm64 and eager PyTorch 2.12.1 CPU used eight workers
or intra-op threads. Eight rounds reversed Go variant order every other
round. Each sample timed 16 steps after one warmup. PyTorch used integer
IDs, a transpose view and dense autograd. GoAI used FP32 IDs and dense
gradients. The shared host had other workloads. An earlier
[paired run](../internal/benchcompare/leadership/evidence/m2-tied-projection-20261231/paired.csv)
without the previous binary measured 8.36 ms for direct Accelerate and
8.77 ms for PyTorch on the larger shape. The ordering varied between runs.

The direct and explicit paths matched bit for bit on the loss and all
table gradient elements within each backend on these fixtures. Maximum
absolute differences versus PyTorch were 9.54e-7 for loss and 1.64e-6
for the gradient. Matrix multiplication order can affect rounding for
other inputs and backends.

### Reproducing the tied projection comparison

Set `BASE` to a checkout of `88e43bd96`. Run from the candidate root on macOS.

```sh
tmp=$(mktemp -d)
(cd "$BASE" && CGO_ENABLED=0 go test -c -o "$tmp/old" ./autograd)
(cd "$BASE" && CGO_ENABLED=1 go test -tags blas -c -o "$tmp/old-blas" ./autograd)
CGO_ENABLED=0 go test -c -o "$tmp/new" ./autograd
CGO_ENABLED=1 go test -tags blas -c -o "$tmp/new-blas" ./autograd
python3 internal/benchcompare/tied_projection_compare.py \
  "$tmp/old" "$tmp/old-blas" "$tmp/new" "$tmp/new-blas"
```

## Shared embedding gradients on Apple M2 Pro, 2026-12-31

Eight 64-token lookups into a 32768 × 512 table, concatenation and dense
backpropagation fell from **19.99 to 1.30 ms** on the default CPU backend.
PyTorch 2.12.1 eager CPU took 14.20 ms. Go allocations fell from 1009.79
to 70.30 MB per pass. All three produced identical values and gradients
for this fixture.

The allocation profile attributed 53% of sampled bytes to embedding
scatter and another 42% to gradient accumulation. A consuming backward
walk now reuses a private dense result for eligible repeated lookups.
Each lookup sums its own duplicate IDs in source order before adding
one row to the running gradient in reverse tape order. A tied projection
can contribute a fresh transpose gradient. Borrowed gradients, gradient
hooks, anomaly detection and unsupported backends keep ordinary dispatch.
Large FP32 transposes use 32 × 32 tiles with ARM64 register shuffles.

### Median milliseconds per forward and backward pass

| Workload | Backend | Before | After | PyTorch |
| --- | --- | ---: | ---: | ---: |
| Eight 64-token segments | CPU | 19.99 | 1.30 | 14.20 |
| Eight 64-token segments with SiLU | CPU | 22.78 | 4.29 | 14.74 |
| Eight 512-token segments with SiLU, 8192 × 256 table | CPU | 10.25 | 5.90 | 3.75 |
| Tied 32768 × 512 projection and cross entropy | CPU | 42.44 | 28.95 | 7.78 |
| Tied 32768 × 512 projection and cross entropy | Accelerate | 32.45 | 19.38 | 7.78 |

PyTorch was faster on the tied cases and the longer SiLU workload.
The fully trainable 16-token checkpoint control was 4.3% slower on CPU
and 7.1% slower with Accelerate. A longer run with 128 iterations per
sample measured 1.4% faster and 1.1% slower respectively. Background
workloads shared the host, so small gaps are uncertain.

[All cases, raw samples and longer controls](../internal/benchcompare/leadership/evidence/m2-shared-embedding-20261231/README.md)

Go 1.27.5 and PyTorch used eight workers or intra-op threads. Eight
interleaved rounds timed 16 FP32 iterations per case after warmup.
Original and optimized GoAI outputs and gradients matched bit for bit
for all 16 shared and tied cases across both backends. Maximum absolute
differences from PyTorch were below 1e-6 for outputs and 2.63e-6 for
gradients. Inputs, parameters and upstream gradients were fixed.

### Reproducing the embedding comparison

Run from the candidate root on macOS. The baseline uses the same
benchmarks with the modified production files restored from `873cb8b6c`.

```sh
tmp=$(mktemp -d)
python3 - "$tmp" <<'PY'
import json, pathlib, subprocess, sys
tmp = pathlib.Path(sys.argv[1])
overlay = {}
for src in ("autograd/autograd.go", "autograd/backward_gather.go",
            "autograd/backward_once.go", "autograd/vjp_transpose.go",
            "backend/cpu/transpose.go"):
    old = tmp / pathlib.Path(src).name
    old.write_bytes(subprocess.check_output(["git", "show", "873cb8b6c:" + src]))
    overlay[str(pathlib.Path(src).resolve())] = str(old)
(tmp / "before.json").write_text(json.dumps({"Replace": overlay}))
PY
CGO_ENABLED=0 go test -c -overlay="$tmp/before.json" -o "$tmp/before" ./autograd
CGO_ENABLED=0 go test -c -o "$tmp/after" ./autograd
CGO_ENABLED=1 go test -c -tags blas -overlay="$tmp/before.json" -o "$tmp/old-blas" ./autograd
CGO_ENABLED=1 go test -c -tags blas -o "$tmp/new-blas" ./autograd
python3 internal/benchcompare/shared_embedding_compare.py \
  "$tmp/before" "$tmp/after" "$tmp/old-blas" "$tmp/new-blas"
```

## Checkpointed adapters on Apple M2 Pro, 2026-12-31

For a 16-token rank-eight adapter with two checkpoint segments, Accelerate
fell from **963.94 to 104.55 µs** per forward and backward pass. PyTorch
took 227.41 µs. Go allocations fell from 68.76 to 0.30 MB. The fully
trainable Accelerate control took 4.8% longer and still allocated the
dense embedding gradient.

Previously, replay computed gradients for every checkpoint input. The
embedding scatter accounted for 89% of sampled allocation bytes on the
16-token whole-block adapter profile. Consuming backward passes now
propagate requested gradients into each replay and skip frozen segments.
Residual additions reduce gradients only on requested branches. Hooks,
anomaly detection and ordinary backward retain full replay.

The residual benchmark gathers repeated IDs from a 32768 × 512 embedding
table and evaluates `SiLU(XW) + X + (XA)B`. The two segments share the
lookup output. The IA³ benchmark rescales each feature by a trainable
vector. Its backward pass partitions features across workers and keeps
each FP64 reduction in row order. ARM64 vectorizes independent features.

### Median microseconds per forward and backward pass

| Workload | Backend | Before | After | PyTorch |
| --- | --- | ---: | ---: | ---: |
| 16 tokens, split, adapter | CPU | 1657.56 | 212.63 | 227.41 |
| 16 tokens, split, adapter | Accelerate | 963.94 | 104.55 | 227.41 |
| 16 tokens, split, all weights | Accelerate | 964.40 | 1010.86 | 1098.47 |
| 256 tokens, split, adapter | Accelerate | 2486.74 | 724.24 | 646.43 |
| 16 × 4096 IA³, checkpointed scale | CPU | 200.75 | 93.50 | 280.36 |
| 512 × 11008 IA³, checkpointed scale | CPU | 7696.00 | 2227.61 | 1639.82 |

[All 54 comparisons, controls, allocation figures and raw samples](../internal/benchcompare/leadership/evidence/m2-checkpoint-20261231/README.md)

Go 1.27.5 and eager PyTorch 2.12.1 CPU used eight workers or intra-op
threads. Eight rounds alternated Go build order and timed 64 FP32
iterations per case after warmup. PyTorch used non-reentrant checkpointing
without RNG state preservation. Inputs were deterministic. The timings
exclude the optimizer. The host ran concurrent background jobs.

Within each Go backend, forward outputs and requested gradients matched
the original implementation bit for bit across all 54 cases. IA³ matched
PyTorch exactly. Maximum absolute differences for the residual block
were 2.10e-5 on CPU and 1.15e-5 on Accelerate. PyTorch was faster on
all 256-token residual cases.

### Reproducing the checkpoint comparison

Run from the candidate root on macOS. The baseline uses the same
benchmark files with the five modified production files from `662e07a4d`.

```sh
tmp=$(mktemp -d)
python3 - "$tmp" <<'PY'
import json, pathlib, subprocess, sys
tmp = pathlib.Path(sys.argv[1])
overlay = {}
for src in ("autograd/autograd.go", "autograd/backward_once.go",
            "autograd/checkpoint.go", "autograd/vjp_ia3.go", "backend/cpu/ia3.go"):
    old = tmp / pathlib.Path(src).name
    old.write_bytes(subprocess.check_output(["git", "show", "662e07a4d:" + src]))
    overlay[str(pathlib.Path(src).resolve())] = str(old)
(tmp / "before.json").write_text(json.dumps({"Replace": overlay}))
PY
CGO_ENABLED=0 go test -c -overlay="$tmp/before.json" -o "$tmp/before" ./autograd
CGO_ENABLED=0 go test -c -o "$tmp/after" ./autograd
CGO_ENABLED=1 go test -c -tags blas -overlay="$tmp/before.json" -o "$tmp/old-blas" ./autograd
CGO_ENABLED=1 go test -c -tags blas -o "$tmp/new-blas" ./autograd
python3 internal/benchcompare/checkpoint_compare.py \
  "$tmp/before" "$tmp/after" "$tmp/old-blas" "$tmp/new-blas"
```

## Mixed optimizer steps on Apple M2 Pro, 2026-12-30

AdamW with FP32 weights and BF16 gradients on a 1024 × 1024 matrix fell
from **12.08 ms to 0.329 ms** with eight threads. PyTorch took 0.588 ms.
The largest external lead was 12.26× on an isolated rank-16 Lion update.
These measurements exclude the model forward pass and gradient computation.

The original profile showed per-element index reconstruction and tensor
access dominating mixed updates. The CPU kernels now process up to 1024
values at a time and gather transposed gradients in 16 × 64 tiles.
FP64 sums and optimizer state keep their original precision. The ARM64
Adam kernel rounds the gradient contribution before adding the old moment,
matching the original scalar mixed-dtype calculation. Overlapping storage
on the mixed path and strided parameters keep the scalar fallback.

### Median microseconds per update with eight threads

All rows here have FP32 parameters and BF16 gradients.

| Optimizer | Matrix | Before | After | PyTorch | Before / after | PyTorch / after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AdamW | 4096 × 16 | 764.35 | 51.19 | 244.35 | 14.93× | 4.77× |
| AdamW | 1024 × 1024 | 12076.33 | 328.88 | 587.99 | 36.72× | 1.79× |
| AdamW | 512 × 512, transposed gradient | 3133.33 | 155.08 | 296.90 | 20.20× | 1.91× |
| SGD | 1024 × 1024 | 9521.83 | 117.84 | 349.13 | 80.80× | 2.96× |
| Momentum SGD | 1024 × 1024 | 9529.19 | 242.86 | 532.97 | 39.24× | 2.19× |
| Lion | 4096 × 16 | 672.22 | 35.01 | 429.04 | 19.20× | 12.26× |
| Lion | 1024 × 1024 | 10685.85 | 238.13 | 1156.76 | 44.87× | 4.86× |

[All 80 comparisons, controls and raw timings](../internal/benchcompare/leadership/evidence/m2-optim-mixed-20261230/README.md)

Go 1.27.5 and eager PyTorch 2.12.1 CPU used one or eight threads. Each
of seven interleaved rounds timed six updates after one warmup. Learning
rate was 1/1024, with 0.01 decay for AdamW and Lion and 0.9 momentum for
momentum SGD. PyTorch ran fused AdamW and momentum SGD, scaled addition
for SGD and a tensor expression for Lion. The times include staging into
FP64 working buffers and converting back to the parameter dtype to match
GoAI's arithmetic. Native lower-precision state and compiled Lion were
outside this comparison. The host had other workloads during timing.

After seven updates the optimized parameters and serialized optimizer state
matched the original bit for bit on all 40 fixtures at eight threads.
PyTorch matched 38 parameter tensors exactly. Maximum absolute differences
in FP64 weights were 3.89e-16 for AdamW and 3.47e-18 for momentum SGD.

### Reproducing the original and final comparison

Run from the candidate root. Both binaries use the same test file.

```sh
tmp=$(mktemp -d)
git show e903d7304:nn/optim.go > "$tmp/old.go"
echo "{\"Replace\":{\"$PWD/nn/optim.go\":\"$tmp/old.go\"}}" > "$tmp/before.json"
CGO_ENABLED=0 go test -c -overlay="$tmp/before.json" -o "$tmp/before" ./nn
CGO_ENABLED=0 go test -c -o "$tmp/after" ./nn
python3 internal/benchcompare/optim_mixed_compare.py "$tmp/before" "$tmp/after"
```

## Microbatch gradient accumulation on Apple M2 Pro, 2026-12-30

Four BF16 microbatches on a 1024 × 1024 matrix fell from **30.61 to
1.27 ms** at eight threads. Including the update of FP32 master weights,
the corresponding SGD fixture fell from 24.50 to 1.39 ms. PyTorch took
1.08 and 1.27 ms respectively. It led on all six large eight-thread
cases and on single-thread FP64. The largest GoAI lead was 2.49× on
single-thread 128 × 128 BF16. The portable variant also beat the native
path on three large eight-thread cases, including FP16 SGD.

The original half-precision and view paths rebuilt tensor indices per
element. Contiguous windows now add directly into FP64 sums. ARM64 widens
eight gradients at a time, keeping each element's microbatch order. The
average still multiplies by the FP64 reciprocal before narrowing. A tiled
gather handles transposed and gapped matrices without a full layout copy.

The first non-nil gradient allocates a parameter's sum. Reset marks buffers
empty and the next contribution overwrites them, starting at positive zero.
Missing gradients still count toward the divisor. A parameter with no
contributions returns a zero tensor once a window has started. In the
32-expert fixture, two active 512 × 512 matrices need 4 MiB of FP64 sums
instead of 64 MiB. Buffers for previously active parameters stay available
for reuse, so the saving depends on how many experts have ever been active.

### Accumulation window medians in microseconds

Each window includes four distinct microbatches, a fresh mean per active
parameter and reset. The SGD rows also apply a plain update to FP32 master
weights at a learning rate of 1/256. Other rows use the gradient dtype for
the parameters. The sparse case requests the means of just two active
experts. The offset case drops the first row of a larger allocation.

Go 1.27.5 darwin/arm64 with cgo disabled and eager PyTorch 2.12.1 CPU used
the thread counts shown. Both use FP64 sums. PyTorch overwrites the sum on
the first batch, adds the next three, then scales and converts. All
12 first-window outputs or updated weights matched byte for byte between
both GoAI versions and PyTorch. Input creation, warmup and the initial sum
allocation are outside timing. Two sets of seven interleaved rounds used
eight windows per timed sample. Other builds and GPU tests shared the host.
Treat small differences with caution.

The portable column disables only the new ARM64 assembly. The last two
columns divide the old GoAI and PyTorch times by the optimized GoAI time.

| Threads | Gradient and case | Before | Portable | After | PyTorch | Before / after | PyTorch / after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | FP32 1024² dense | 1961.49 | 2125.83 | 1538.30 | 1115.05 | 1.28× | 0.72× |
| 8 | FP64 1024² dense | 2189.16 | 1588.78 | 1647.30 | 766.94 | 1.33× | 0.47× |
| 8 | FP16 1024² dense | 31653.64 | 1386.03 | 1465.72 | 1103.41 | 21.60× | 0.75× |
| 8 | BF16 1024² dense | 30613.86 | 1324.33 | 1272.29 | 1081.51 | 24.06× | 0.85× |
| 8 | FP16 1024² SGD | 24371.86 | 1606.94 | 1822.90 | 1220.25 | 13.37× | 0.67× |
| 8 | BF16 1024² SGD | 24501.89 | 1542.20 | 1388.87 | 1269.03 | 17.64× | 0.91× |
| 8 | FP16 128² dense | 500.55 | 47.34 | 18.76 | 35.23 | 26.68× | 1.88× |
| 8 | BF16 128² dense | 478.36 | 45.12 | 18.28 | 41.03 | 26.17× | 2.24× |
| 8 | FP32 512² offset | 5437.61 | 434.50 | 279.61 | 500.77 | 19.45× | 1.79× |
| 8 | FP32 512² transpose | 5499.28 | 499.08 | 479.21 | 836.01 | 11.48× | 1.74× |
| 8 | BF16 512² transpose | 7652.15 | 472.53 | 465.42 | 850.22 | 16.44× | 1.83× |
| 8 | FP32 512² sparse | 1693.57 | 898.34 | 623.42 | 984.67 | 2.72× | 1.58× |
| 1 | FP32 1024² dense | 3070.87 | 2406.05 | 1224.67 | 1837.17 | 2.51× | 1.50× |
| 1 | FP64 1024² dense | 3413.64 | 2641.39 | 1813.00 | 1286.89 | 1.88× | 0.71× |
| 1 | FP16 1024² dense | 31856.23 | 2594.79 | 1024.72 | 1840.29 | 31.09× | 1.80× |
| 1 | BF16 1024² dense | 31168.16 | 2416.44 | 1036.31 | 2097.80 | 30.08× | 2.02× |
| 1 | FP16 1024² SGD | 24902.02 | 2852.06 | 1242.85 | 1927.71 | 20.04× | 1.55× |
| 1 | BF16 1024² SGD | 24707.35 | 2572.34 | 1219.86 | 1933.06 | 20.25× | 1.58× |
| 1 | FP16 128² dense | 504.14 | 46.17 | 16.11 | 35.67 | 31.29× | 2.21× |
| 1 | BF16 128² dense | 482.99 | 43.41 | 16.24 | 40.39 | 29.74× | 2.49× |
| 1 | FP32 512² offset | 5504.92 | 537.04 | 272.00 | 414.23 | 20.24× | 1.52× |
| 1 | FP32 512² transpose | 5518.54 | 1005.50 | 859.12 | 1488.59 | 6.42× | 1.73× |
| 1 | BF16 512² transpose | 7758.39 | 1121.62 | 972.97 | 1474.07 | 7.97× | 1.52× |
| 1 | FP32 512² sparse | 2036.44 | 1132.21 | 527.19 | 835.67 | 3.86× | 1.59× |

[Raw timings and allocation counts in bytes](../internal/benchcompare/leadership/evidence/m2-accum-20261230/timings.csv)

### Reproducing the accumulation benchmarks

From the candidate root on ARM64, compile the same benchmark with the
original accumulator, with the portable helpers and with native helpers.
The Python driver runs seven rounds per invocation.

```sh
tmp=$(mktemp -d)
git show 365a3f036:nn/accum.go > "$tmp/before.go"
tail -n +3 nn/accum_other.go > "$tmp/portable.go"
echo "{\"Replace\":{\"$PWD/nn/accum.go\":\"$tmp/before.go\"}}" > "$tmp/before.json"
echo "{\"Replace\":{\"$PWD/nn/accum_arm64.go\":\"$tmp/portable.go\",\"$PWD/nn/accum_arm64.s\":\"\"}}" > "$tmp/portable.json"
export CGO_ENABLED=0
go test -c -overlay="$tmp/before.json" -o "$tmp/before" ./nn
go test -c -overlay="$tmp/portable.json" -o "$tmp/portable" ./nn
go test -c -o "$tmp/after" ./nn
python3 internal/benchcompare/accum_compare.py "$tmp/before" "$tmp/portable" "$tmp/after"
```

## Generalized distillation and softmax on Apple M2 Pro, 2026-12-30

For 64 rows of 128256 FP32 logits, the generalized distillation loss
and student gradient fell from **190.58 to 54.61 ms** in the default
build and from **138.41 to 24.97 ms** with Go SIMD. Eager PyTorch took
24.33 ms. The default build allocated 136.42 MB per call, down from
1182.02 MB. The SIMD build allocated 164.37 MB after fusion.

The original profile showed exponential, logarithm and gradient passes
over the full vocabulary. The CPU tape now keeps two softmax outputs
and a single divergence operation. Its backward pass recomputes logarithms
in tiles of 1024 elements. When only student gradients are needed,
`BackwardOnce` skips the teacher branch unless it has a requested ancestor.
The default build reduces at most 1048576 terms at a time in the original
order. Native FP32 SIMD retains the full term buffer for large inputs to
preserve vector and scalar log boundaries. Custom recorders, explicit
routing and anomaly detection keep the original operations.

The default ARM64 softmax stores FP32 exponentials while summing unrounded
FP64 values in feature order. Backward distributes independent rows across
workers. Original and optimized GoAI outputs and gradients matched bit for
bit for all ten fixtures in each build.

### Median milliseconds per forward and backward pass

| Operation and shape | Default before | Default after | SIMD before | SIMD after | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| GKD FP32 128 × 8192 | 26.522 | 8.861 | 19.996 | 3.808 | 3.073 |
| GKD FP32 64 × 128256 | 190.583 | 54.611 | 138.406 | 24.966 | 24.333 |
| Softmax FP32 1 × 32000 | 0.248 | 0.202 | 0.110 | 0.104 | 0.074 |
| Softmax FP32 32 × 2048 | 0.352 | 0.197 | 0.209 | 0.153 | 0.132 |
| Softmax FP32 512 × 512 | 1.281 | 0.536 | 0.714 | 0.415 | 0.206 |
| Softmax FP32 64 × 128256 | 33.464 | 8.022 | 17.281 | 5.261 | 3.264 |
| Softmax FP64 1 × 32000 | 0.205 | 0.210 | 0.252 | 0.227 | 0.154 |
| Softmax FP64 32 × 2048 | 0.301 | 0.226 | 0.342 | 0.253 | 0.159 |
| Softmax FP64 512 × 512 | 0.882 | 0.559 | 0.986 | 0.699 | 0.300 |
| Softmax FP64 64 × 128256 | 24.405 | 9.510 | 25.126 | 12.125 | 8.477 |

PyTorch was faster on every fixture. The single-row default FP64 control
took 2.8% longer. Multi-row backward dispatch adds small worker allocations.
The shared host had background media indexing, so small gaps are uncertain.

### Reproducing the comparison

Go 1.27.5 darwin/arm64 and PyTorch 2.12.1 eager CPU used eight threads.
Seven interleaved rounds each timed six calls per case. GKD uses β=0.5
and recomputes both distributions with a fixed teacher. Softmax uses a
nonuniform upstream gradient. Inputs use identical periodic values.
GoAI uses ordered FP64 reductions, while PyTorch uses native reductions.
The measurements exclude the language model, optimizer and input setup.

[Per-round timings and Go allocations](../internal/benchcompare/leadership/evidence/m2-gkd-20261230/timings.csv)

Build the same benchmark file in both trees. Set `BASE` to a checkout of
`554a05bfd` with `nn/gkd_training_bench_test.go` copied into it. From the
candidate root run the following commands.

```sh
(cd "$BASE" && CGO_ENABLED=0 go test -c -o /tmp/gkd-before ./nn)
CGO_ENABLED=0 go test -c -o /tmp/gkd-after ./nn
(cd "$BASE" && GOEXPERIMENT=simd go test -c -o /tmp/gkd-before-simd ./nn)
GOEXPERIMENT=simd go test -c -o /tmp/gkd-after-simd ./nn
GOMAXPROCS=8 python3 internal/benchcompare/gkd_compare.py \
  /tmp/gkd-before /tmp/gkd-after /tmp/gkd-before-simd /tmp/gkd-after-simd
```

## QK-Clip on Apple M2 Pro, 2026-12-30

The 1024-token causal probe for MuonClip fell from 445.19 to 1.91 ms
(233×). PyTorch took 2.34 ms (1.23×). These measurements cover the
per-head maxima and the optional weight correction separately. They do
not measure a training step.

The scalar profile attributed about 75% of CPU samples to tensor reads.
The portable implementation reads each query feature once for four keys
and keeps the original FP64 accumulation order. The M2 kernel packs up to
1024 keys at a time and reduces a single 16 × 32 score tile per worker.
It skips future blocks and masks the causal diagonal and incomplete tiles.
Half and strided inputs need extra scratch for one head per worker.
Clipping scales only the affected columns, in parallel across rows.

Median microseconds per call, seven interleaved rounds of eight calls,
Go 1.27.5 with cgo disabled and eight workers, PyTorch 2.12.1 eager CPU
with eight intra-op threads. Each row lists query length, key length,
head count and head width. The portable trial covers FP32 probes only.

| Probe | Mask | Before | Portable | M2 | PyTorch |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 64 × 64 × 4 × 64 | causal | 661.92 | 79.81 | 26.58 | 25.92 |
| FP32 256 × 256 × 8 × 64 | causal | 12716.30 | 821.47 | 133.00 | 220.73 |
| FP32 512 × 512 × 8 × 64 | full | 104445.09 | 4822.58 | 576.83 | 461.40 |
| FP32 1024 × 1024 × 8 × 128 | causal | 445194.59 | 23614.24 | 1911.47 | 2342.19 |
| FP32 259 × 413 × 8 × 64 | causal | 17777.56 | 771.77 | 165.89 | 412.14 |
| FP32 128 × 256 × 4 × 37 | full | 6728.44 | 409.97 | 75.68 | 70.54 |
| FP16 512 × 512 × 8 × 64 | causal | 61357.56 | — | 422.82 | 762.57 |
| BF16 512 × 512 × 8 × 64 | causal | 63714.20 | — | 410.31 | 724.40 |

PyTorch uses FP32 batched matrix multiplication, a prebuilt causal mask
where needed, a maximum reduction and FP64 scaling. The deterministic
inputs are multiples of 1/64 with products and sums exactly representable
in FP32. All 56 head maxima matched exactly. Arbitrary inputs can round
differently. PyTorch was faster on both full probes and the smallest
causal probe. The widest lead over PyTorch was 2.48× on unequal lengths,
where GoAI can skip the unreachable suffix of keys.

For two 2048 × 2048 projections, four of 16 heads exceed the threshold
of 225 with peaks of 256. Both implementations multiply their columns
in place by 15/16. PyTorch was faster for every weight dtype. GoAI
retains FP64 scale arithmetic and adds worker dispatch allocations.

| Weight dtype | Before (µs) | After (µs) | PyTorch (µs) |
| --- | ---: | ---: | ---: |
| FP32 | 11953.64 | 572.71 | 432.69 |
| FP64 | 12822.63 | 948.60 | 770.77 |
| FP16 | 15346.37 | 986.88 | 348.24 |
| BF16 | 13749.10 | 1001.82 | 373.23 |

[Per-round timings and Go allocations](../internal/benchcompare/leadership/evidence/m2-qkclip-20261230/timings.csv)

Use the same benchmark file with the original implementation from
`957b80b3f`. To isolate the portable scan on M2, make `qkPeakAMX` return
`0, false`. Run each Go variant once per round and time the Python
script's cases in the same round. The standalone script runs seven rounds.

```sh
CGO_ENABLED=0 go test ./nn -run '^$' -bench '^BenchmarkQK(ProbeF32|ProbeHalf|ClipWeights)$' -cpu 8 -benchtime 8x -benchmem
python3 internal/benchcompare/qkclip_compare.py
```

## Preference-training log probabilities on Apple M2 Pro, 2026-12-30

For 64 tokens and a vocabulary of 128256 entries, computing the selected
log probabilities, GRPO loss and policy-logit gradient fell from **35.92
to 10.20 ms** in the default CPU build. Allocated bytes fell from 361.32 MB
to 32.84 MB. PyTorch 2.12.1 took 4.58 ms with log-softmax and gather.

The CPU implementation processes vocabulary rows independently. It
subtracts the maximum before taking the log normalizer, rounds at the
same dtype boundaries as the individual operations, and recomputes
exponentials into the final gradient buffer during backward. This avoids
keeping intermediate logits and exponentials on the tape. The gradient
keeps the original ordered reduction and first-maximum tie rule. Explicit
routing, custom recorders, anomaly detection and unsupported layouts keep
the composite path. The native SIMD build uses a flat temporary when it
cannot preserve its exponential kernel's vector and scalar split with
row tiling.

| Tokens × vocabulary | Work | Default before → after (ms) | SIMD before → after (ms) | PyTorch gather (ms) | PyTorch CE (ms) |
|---|---|---:|---:|---:|---:|
| 32 × 4096 | Forward | 0.512 → 0.104 | 0.337 → 0.185 | 0.112 | 0.109 |
| 32 × 4096 | Weighted gradient | 1.33 → 0.29 | 1.02 → 0.39 | 0.29 | 0.28 |
| 32 × 4096 | GRPO | 1.24 → 0.30 | 1.13 → 0.40 | 0.31 | 0.37 |
| 128 × 32000 | Forward | 8.36 → 2.00 | 3.55 → 1.74 | 1.20 | 1.04 |
| 128 × 32000 | Weighted gradient | 18.02 → 5.23 | 12.82 → 4.59 | 2.70 | 2.36 |
| 128 × 32000 | GRPO | 18.51 → 5.21 | 13.05 → 4.03 | 2.51 | 2.59 |
| 64 × 128256 | Forward | 16.90 → 3.93 | 6.31 → 3.04 | 2.37 | 2.16 |
| 64 × 128256 | Weighted gradient | 34.68 → 10.21 | 25.72 → 7.90 | 5.24 | 4.70 |
| 64 × 128256 | GRPO | 35.92 → 10.20 | 23.56 → 8.66 | 4.58 | 4.76 |

Go 1.27.5 darwin/arm64, eight workers, seven interleaved rounds, one
warmup and five timed calls per sample. All cases start from matching
FP32 logits and integer targets. Both gradient rows include the forward
pass. The weighted gradient uses a nonuniform cotangent. GRPO uses the
same weights as advantages, fixed old and reference log probabilities
of −10 and −10.25, clipping at 0.2 and KL coefficient 0.04. It excludes
model evaluation, sampling and optimizer updates. PyTorch uses eager
log-softmax with gather or negated unreduced cross-entropy, each with
native floating-point arithmetic. The default GoAI build widens the
exponential evaluation and sums rounded exponentials in FP64.

[Individual timings and allocation counts](../internal/benchcompare/leadership/evidence/m2-logprobs-20261230/timings.csv)
label the two Go builds before/after and simdbefore/simdafter. Copy
`nn/logprobs_training_bench_test.go` to revision `b33910a26` for the
baseline.

```sh
export GOMAXPROCS=8
CGO_ENABLED=0 go test ./nn -run '^$' -bench '^BenchmarkPreferenceLogProbs$' -benchtime 5x -benchmem
CGO_ENABLED=1 GOEXPERIMENT=simd go test ./nn -run '^$' -bench '^BenchmarkPreferenceLogProbs$' -benchtime 5x -benchmem
.venv/bin/python internal/benchcompare/token_logprobs_compare.py
```

## Sparse MoE training on Apple M2 Pro, 2026-12-30

On the 128-expert top-2 fixture, the default CPU build took **24.43 ms**
per forward and backward pass, down from 43.27 ms. Allocation fell from
309.12 to 41.74 MB. The Accelerate build took 11.59 ms, compared with
10.78 ms for eager PyTorch 2.12.1.

The recorded host path joins active expert outputs in expert order,
gathers the selected gate weights once and scatters once into the output.
The consuming backward pass can group adjacent input gathers into a single
scatter. It visits the expert batches in reverse tape order and checks
that each batch has strictly increasing row IDs. Repeated IDs within a
batch keep their original local reduction. The ungrouped path remains
available for explicit operator routing, unsupported backends and dense
expert selection. Hooks and anomaly detection keep individual VJPs.

| Tokens × width | Experts / selected | Pure Go before → after (ms) | Accelerate before → after (ms) | PyTorch (ms) | Pure Go MB before → after |
|---|---:|---:|---:|---:|---:|
| 256 × 128 | 8 / 2 | 7.69 → 7.17 | 2.28 → 2.06 | 2.01 | 16.97 → 13.87 |
| 512 × 128 | 64 / 2 | 40.67 → 33.62 | 14.87 → 9.27 | 9.47 | 130.04 → 47.53 |
| 1024 × 64 | 128 / 2 | 43.27 → 24.43 | 30.19 → 11.59 | 10.78 | 309.12 → 41.74 |
| 128 × 64 | 8 / 8 | 4.92 → 4.41 | 2.18 → 2.17 | 1.72 | 9.12 → 9.11 |

The all-expert control runs the original graph. Its timing spread illustrates
why small differences should be treated cautiously. On the 128-expert
fixture, packing the forward graph alone took 29.44 ms and allocated
108.67 MB in the pure-Go build. A separate AMX tile-tail experiment had
mixed results across shapes and was discarded.

Go 1.27.5 darwin/arm64, eight workers, seven interleaved rounds, one warmup
and five timed passes per sample. The FP32 workload includes the router,
top-k selection, SwiGLU experts with twice the input width, and gradients
of the input and participating parameters using an all-ones cotangent.
It excludes optimizer updates. PyTorch reads the same weights and inputs,
verifies the selected expert sets and uses stable routing by expert.
The implementations use their native matrix accumulation and activation
kernels. [Per-round timing and allocation data](../internal/benchcompare/leadership/evidence/m2-moe-training-20261230/timings.csv)
label the pure-Go baseline, forward packing and final versions original,
scat and final. The Accelerate versions are acc0 and acc1. Copy the
benchmark file into revision `ac6db8a1f` for the baseline.

```sh
fixtures=$(mktemp -d)
export GOMAXPROCS=8
GOAI_BENCH_MOE_EXPORT="$fixtures" CGO_ENABLED=0 go test ./nn -run '^$' -bench '^BenchmarkRoutedMoE$' -benchtime 1x
CGO_ENABLED=0 go test ./nn -run '^$' -bench '^BenchmarkRoutedMoE$' -benchtime 5x -benchmem
CGO_ENABLED=1 GOEXPERIMENT=simd go test ./nn -run '^$' -bench '^BenchmarkRoutedMoE$' -benchtime 5x -benchmem
.venv/bin/python internal/benchcompare/moe_routed_compare.py "$fixtures"
```

## GPT AdamW session storage on Apple M2 Pro, 2026-12-30

The default CPU build now uses the existing bounded GPT workspace on physical
M2 systems for eligible FP32 sessions of at least 128 tokens. In the six-layer
case, median allocation per step fell from 244.36 MB to 1.60 MB after warmup.
The workspace can hold up to 256 MiB until the session closes. Allocation per
step excludes that retained capacity and does not measure peak memory.

The embedding scatter uses the reference kernel on the session device.
This avoids allocating a new dense embedding gradient on the heap for
every step. Combined QKV projection and private residual reuse remain
available. Tests compare all parameter bits against the ordinary gradient
and optimizer path across three changing batches and check that previously
returned losses survive buffer reuse.

| Shape | Pure Go before (ms) | Pure Go after (ms) | Allocated MB before → after | GoAI Accelerate (ms) | PyTorch 2.12.1 (ms) |
|---|---:|---:|---:|---:|---:|
| GPT | 100.18 | 95.15 | 244.36 → 1.60 | 51.33 | 54.75 |
| WideVocabulary | 37.42 | 37.26 | 137.32 → 35.08 | 18.94 | 19.89 |
| Short | 7.27 | 6.98 | 15.27 → 0.23 | 3.20 | 4.72 |
| Long | 34.71 | 34.30 | 79.31 → 3.05 | 14.65 | 17.36 |

Go 1.27.5 darwin/arm64, eight workers. Seven interleaved rounds per
implementation, one warmup step then six timed updates per round.
Each update includes token and position lookup, causal attention,
mean cross-entropy, backward and FP32 AdamW. The learning rate is 0.001
and weight decay is 0.1. All runs start from the same FP32 weights and use
token IDs and targets 0 through sequence length minus one. PyTorch uses
scaled dot product attention and fused AdamW. The pure-Go build uses
FP64 accumulation for FP32 matrix products. The opt-in cgo SIMD build
uses Accelerate. Native arithmetic differs between implementations.

| Shape | Vocabulary | Tokens | Width | Heads | Layers | FFN |
|---|---:|---:|---:|---:|---:|---:|
| GPT | 4096 | 256 | 512 | 8 | 6 | 2048 |
| WideVocabulary | 32768 | 128 | 256 | 4 | 2 | 1024 |
| Short | 4096 | 128 | 128 | 2 | 2 | 512 |
| Long | 4096 | 512 | 256 | 4 | 2 | 1024 |

The wide and long time differences are small. The clear benefit in both
cases is lower allocation. A separate Accelerate trial moved the scatter
and enabled in-place residual reuse there too. Its eight-step medians
were mixed, including 14.52 → 14.75 ms for Long. That change was discarded.
[Per-round timings and allocated bytes](../internal/benchcompare/leadership/evidence/m2-adamw-workspace-20261230/timings.csv)
cover both experiments. To reproduce the baseline, run the same benchmark
with the CPU backend files from the parent revision. Export weights once
before timing so disk I/O stays outside the comparison.

```sh
fixtures=$(mktemp -d)
export GOMAXPROCS=8
GOAI_BENCH_ADAMW_EXPORT="$fixtures" CGO_ENABLED=0 go test ./internal/benchcompare -run '^$' -bench '^BenchmarkCPUAdamWTraining$' -benchtime 1x
CGO_ENABLED=0 go test ./internal/benchcompare -run '^$' -bench '^BenchmarkCPUAdamWTraining$' -benchtime 6x
CGO_ENABLED=1 GOEXPERIMENT=simd go test ./internal/benchcompare -run '^$' -bench '^BenchmarkCPUAdamWTraining$' -benchtime 6x
.venv/bin/python internal/benchcompare/cpu_adamw_compare.py "$fixtures"
```

## Embedding table views on Apple M2 Pro, 2026-12-30

Gathering 16 tokens from an offset FP32 embedding table now takes **1.60 µs**
versus **1.99 µs in PyTorch 2.12.1**. The GoAI reference kernel, also used
by the CPU fallback, previously copied all 32768 × 512 elements to gather
8192. Sliced, padded and transposed tables now allocate 33,000 bytes per
call, down from about 67.1 MB. Dense tables already avoided that allocation.

| Table layout | GoAI before (µs) | GoAI after (µs) | PyTorch (µs) | GoAI speedup vs PyTorch |
|---|---:|---:|---:|---:|
| Dense | 1.706 | 1.665 | 2.035 | 1.22× |
| One-row offset | 3141.430 | 1.602 | 1.989 | 1.24× |
| Padded stride 515 | 3772.551 | 1.700 | 1.989 | 1.17× |
| Transposed | 21241.396 | 18.894 | 25.111 | 1.33× |

GoAI uses the actual view offset and strides. A short strip of eight columns
at a time reduced the transposed gather from 26.0 to 19.0 µs in a separate
four-round comparison with direct row-wise strided reads. Both approaches
return a fresh dense result. These are forward lookups only.

Go 1.27.5 darwin/arm64, eight workers. Seven interleaved rounds against
`31fa94b10`'s embed.go using the same benchmark. Each Go case ran for
200 ms. Each PyTorch sample used 5000 calls to functional.embedding after
50 warmups. The identical 16 token IDs include three repeats. GoAI takes
FP32 indices and PyTorch takes int64 indices. See [per-round measurements](../internal/benchcompare/leadership/evidence/m2-amp-prefix-20261230/timings.csv).

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./backend/ref -run '^$' -bench '^BenchmarkEmbedViews$' -benchtime 200ms
.venv/bin/python internal/benchcompare/embedding_views_compare.py
```

## Frozen embeddings and LoRA on Apple M2 Pro, 2026-12-30

Training only the adapter took **53 µs with Accelerate** versus **62 µs
with PyTorch 2.12.1**. The pure-Go CPU backend took 184 µs. GoAI's
`BackwardOnce` tracks which tensors depend on requested gradients. It skips
matrix products and dense embedding scatters on frozen branches. Hooks
and anomaly checks still see the full backward pass. In the adapter-only
case, Accelerate allocated 268,506 bytes per call, down from 67,509,973.

Median microseconds per forward and backward pass, excluding updates.
The baseline already skipped unused leaf matrix gradients but did not
track dependencies through the lookup and projection.

| Trainable parameters | CPU before | CPU after | Accelerate before | Accelerate after | PyTorch |
|---|---:|---:|---:|---:|---:|
| Adapter only | 1303 | 184 | 777 | 53 | 62 |
| Adapter and projection | 1361 | 553 | 770 | 123 | 117 |
| All, including the embedding table | 1634 | 1698 | 814 | 879 | 929 |

The all-trainable control gained no pruning. A separate ten-round check
alternating which binary ran first, 500 ms per case, measured 1727 → 1800 µs
on pure Go and 805 → 809 µs with Accelerate. The pure-Go median remained
4.2% slower. The large gains apply to frozen parameters.

The forward pass gathers 16 tokens, including repeats, from a 32768 × 512
table, applies a 512 × 512 projection, and runs a 512 × 512 LoRA layer
with rank 8 and alpha 16. The workload uses deterministic F32 data, native
backend accumulation, an all-ones cotangent and dense table gradients
when requested. GoAI uses F32 token IDs and PyTorch uses integer indices.
Go 1.27.5 darwin/arm64, eight workers. Seven interleaved rounds, 200 ms
per Go case, 1000 PyTorch iterations per sample for the frozen cases and
50 for all parameters after warmup. [Per-round timings for both comparisons](../internal/benchcompare/leadership/evidence/m2-amp-prefix-20261230/timings.csv)
include minima, maxima and Go allocation medians.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkFrozenPrefix$' -benchtime 200ms
GOMAXPROCS=8 go test -tags blas ./nn -run '^$' -bench '^BenchmarkBLASFrozenPrefix$' -benchtime 200ms
.venv/bin/python internal/benchcompare/frozen_prefix_compare.py
```

## Knowledge distillation on Apple M2 Pro, 2026-12-30

The CPU forward and backward passes now reuse the probability rows for
temperature-scaled logits and evaluate exponentials with the existing
ordered FP64 sum. The two divisions and the KL formula keep their original
order. The reference forward pass widens FP32 logits on demand, avoiding
two full FP64 arrays. At 256 × 50000 this saved 204.8 MB per evaluation.

| Workload | GoAI before (ms) | GoAI after (ms) | PyTorch 2.12.1 (ms) | GoAI allocated MB before → after |
|---|---:|---:|---:|---:|
| CPU loss and student gradient, 128 × 8192 | 7.36 | 3.53 | 2.30 | 6.83 → 6.30 |
| CPU loss and student gradient, 256 × 50000 | 84.56 | 36.49 | 18.80 | 67.26 → 64.05 |
| Reference loss only, 256 × 50000 | 54.29 | 42.78 | — | 211.23 → 6.43 |

Go 1.27.5 darwin/arm64, eight workers, seven interleaved rounds of four
iterations each. The two training cases use matching FP32 logits, a
frozen teacher, temperature 2 and a batch mean scaled by 4. PyTorch uses
eager softmax, log-softmax and KL divergence with FP32 arithmetic. GoAI
retains FP64 intermediates. The student gradient still takes longer with
GoAI. The benchmark excludes model projections and optimizer updates.
The reference-only case uses its existing sinusoidal input fixture.
[Individual timings](../internal/benchcompare/leadership/evidence/m2-distillation-20261230/timings.csv)
cover all three cases. Run the new benchmark against the parent sources for
the baseline.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkDistillTraining$' -benchtime 4x
CGO_ENABLED=0 GOMAXPROCS=8 go test ./backend/ref -run '^$' -bench '^BenchmarkDistill_F32_256x50000$' -benchtime 4x
.venv/bin/python internal/benchcompare/distill_compare.py
```

## Fused half-gradient unscaling on Apple M2 Pro, 2026-12-30

The Darwin arm64 kernel widens half values, scales them and checks input
exponents in one pass. It runs only when the reciprocal is finite and
exactly representable in FP32, with default floating-point control settings.
Nonfinite chunks replay through the original path. This preserves the FP64
overflow decision even when the final FP32 conversion overflows.

| 1024 × 1024, median µs | Before fusion | Fused | PyTorch 2.12.1 |
|---|---:|---:|---:|
| FP16 into existing storage | 103.2 | 62.9 | — |
| BF16 into existing storage | 95.0 | 63.7 | — |
| FP16 unscale with allocation | 229.4 | 157.4 | 130.9 |
| BF16 unscale with allocation | 220.1 | 152.3 | 130.5 |
| FP16 unscale + AdamW + sync | 425.1 | 376.4 | 344.1 |
| BF16 unscale + AdamW + sync | 433.2 | 378.5 | 410.8 |

The portable single-pass scalar prototype was slower than the existing
two vector passes and was discarded. This follow-up uses the same inputs
and scale as the mixed-precision benchmark below. Go 1.27.5 darwin/arm64,
eight workers, nine interleaved rounds, 200 ms per Go case and 200 PyTorch
iterations per sample after warmup. The PyTorch FP16 update was faster in
this run. The earlier comparison and this one differ in both timing and
ordering, so the small lead in either direction is inconclusive.
[Individual samples](../internal/benchcompare/leadership/evidence/m2-amp-prefix-20261230/timings.csv)
are under the unscale suite. To reproduce the two-pass baseline, return
zero from unscaleHalfPrefix in the Darwin arm64 build.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkUnscaleInto$' -benchtime 200ms
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkAMPStorage$/./(Unscale|AdamW)$' -benchtime 200ms
.venv/bin/python internal/benchcompare/amp_storage_compare.py
```

## Mixed-precision CPU updates on Apple M2 Pro, 2026-12-30

On a 1024 × 1024 matrix, GoAI's FP16 unscale, AdamW update and weight
sync took **455 µs**, compared with **482 µs** for PyTorch 2.12.1 fused
AdamW. The largest change was in weight sync. The original code allocated
two half tensors and indexed each element individually. The new path writes
directly to the compute view, preserving the master and all values outside
the view. Unscaling alone remains slower than PyTorch.

Times are median microseconds per operation. The portable column measures
the new Go loops with existing widening and optimizer kernels, before the
new NEON narrowing and buffered conversions. A dash means no matched
external measurement.

| Operation | Baseline | Portable | Final | PyTorch | Baseline / final |
|---|---:|---:|---:|---:|---:|
| FP16 sync | 12649 | 458 | 56.8 | 69.5 | 222.5× |
| BF16 sync | 9526 | 211 | 72.5 | 96.8 | 131.5× |
| Simulated FP16 in FP32 storage | 2365 | 478 | 86.1 | — | 27.5× |
| Simulated BF16 in FP32 storage | 995 | 217 | 87.2 | — | 11.4× |
| FP16 unscale and finite check | 8366 | 228 | 231 | 158 | 36.2× |
| BF16 unscale and finite check | 8115 | 227 | 227 | 160 | 35.7× |
| FP16 norm and clipping | 15418 | 1917 | 1431 | — | 10.8× |
| BF16 norm and clipping | 13270 | 1619 | 1453 | — | 9.1× |
| FP16 unscale + AdamW + sync | 21036 | 931 | 455 | 482 | 46.3× |
| BF16 unscale + AdamW + sync | 17646 | 557 | 455 | 489 | 38.8× |
| Tensor cast from FP32 to FP16 | 2283 | — | 180 | — | 12.7× |
| Tensor cast from FP32 to BF16 | 754 | — | 231 | — | 3.3× |

The matched cases use identical finite input patterns, FP32 master weights,
FP32 moments, loss scale 65536, learning rate 0.0001 and weight decay 0.01.
Both unscale implementations allocate a fresh FP32 gradient. GoAI checks
the product in FP64 before narrowing. PyTorch uses its native AMP check
and FP32 scaling. The chosen power-of-two scale is exact on this input.
The combined benchmark excludes forward and backward. The two optimizers
use their native update order and are not assumed bit-identical across
libraries. The tensor cast includes allocation, while sync reuses the
destination. Seven interleaved rounds, Go 1.27.5 darwin/arm64, eight
workers, 150 ms per Go case, 200 iterations per PyTorch case after warmup.
For the baseline use the versions of nn/amp.go, nn/optim.go, tensor/half.go
and tensor/tensor.go from `31fa94b10` with the same benchmark files.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkAMPStorage$' -benchtime 150ms
CGO_ENABLED=0 GOMAXPROCS=8 go test ./tensor -run '^$' -bench '^BenchmarkCastHalfStorage$' -benchtime 150ms
.venv/bin/python internal/benchcompare/amp_storage_compare.py
```

## GPT CPU training on Apple M2 Pro, 2026-12-30

The direct CPU forward, cross-entropy and backward pass fell from **103.69 ms
to 97.18 ms** per sequence (6.28% less time). The model uses F32, six layers,
256 tokens, width 512, eight heads, FFN width 2048 and vocabulary 4096.
The benchmark excludes parameter updates. This is a GoAI-only comparison.

A profile identified the widened AMX matrix path. The output scan now uses
the existing NEON finite check. A nonfinite result still receives the scalar
NaN check so infinity remains valid and NaN triggers the original replay.
The adapter measurements below preceded this independent change.

Go 1.27.5 darwin/arm64, eight workers, nine interleaved rounds with six timed
steps per arm. Median times were 103.69 ms unchanged, 97.18 ms with the scan,
103.15 ms with alternating tile buffers, and 94.89 ms with both changes.
Alternating buffers alone won only four of nine pairs and required a second
4 KiB scratch tile per worker. Only the scan was retained.

```sh
CGO_ENABLED=0 go test ./internal/benchcompare -run '^$' -bench '^BenchmarkCPUGPTTrainingStep$' -cpu 8 -benchtime 6x
```

## APOLLO optimizer updates on Apple M2 Pro, 2026-12-30

The full rank-128 APOLLO update for a 4096 × 256 matrix fell from
154.20 ms to 2.99 ms. The optimizer still regenerates the Gaussian basis
from the same two seeds each step. It reads dense gradients directly,
saves channel energies before overwriting the projected gradient with
its Adam update, and recomputes scaled values during weight writeback.
The norm-growth limiter uses the original row-major sum. Overlapping
weights and gradients keep an independent snapshot.

### Full update including basis generation

Median milliseconds per update, one FP32 weight matrix. Rank 1 selects
APOLLO-Mini with tensor-wide scaling. The projection column measures
the intermediate implementation that uses the shared GaLore projection
and Adam routines but still materializes the full scaled gradient.

| Shape | Rank | Before | Projection | Final | Allocated MB before → after |
|---|---:|---:|---:|---:|---:|
| 256 × 4096 | 1 | 7.77 | 7.94 | 1.77 | 8.46 → 0.003 |
| 256 × 4096 | 16 | 14.86 | 8.39 | 2.10 | 9.51 → 0.109 |
| 256 × 4096 | 128 | 67.03 | 9.72 | 3.02 | 17.08 → 0.590 |
| 4096 × 256 | 1 | 8.29 | 7.44 | 1.86 | 8.55 → 0.003 |
| 4096 × 256 | 16 | 25.02 | 8.20 | 2.04 | 9.60 → 0.109 |
| 4096 × 256 | 128 | 154.20 | 9.82 | 2.99 | 17.17 → 1.035 |

The existing eight-matrix 512 × 512 FP64 benchmark took 3.02 ms per
optimizer step versus 23.93 ms before. The byte counts measure allocations
and exclude scratch retained by the shared projection pools.

### Matched update after sampling the projection

GoAI exports the Gaussian bases before timing. Both implementations use
these exact values and the same FP32 weight and gradient patterns. The
measured work includes projection, FP64 Adam moments, adaptive scaling,
the norm-growth limiter and the full weight update. The external comparison
uses the equations in eager PyTorch 2.12.1. It excludes random generation,
model evaluation and file I/O. Both use a learning rate of 0.001 and
a growth cap of 1.01. Native arithmetic and reduction orders may differ.

| Shape | Rank | GoAI (ms) | PyTorch (ms) | PyTorch time / GoAI time |
|---|---:|---:|---:|---:|
| 256 × 4096 | 1 | 1.88 | 1.44 | 0.77× |
| 256 × 4096 | 16 | 2.11 | 3.15 | 1.49× |
| 256 × 4096 | 128 | 2.67 | 4.01 | 1.50× |
| 4096 × 256 | 1 | 1.85 | 1.34 | 0.72× |
| 4096 × 256 | 16 | 2.12 | 1.92 | 0.91× |
| 4096 × 256 | 128 | 3.08 | 2.54 | 0.82× |

Go 1.27.5 darwin/arm64, eight workers. Seven interleaved rounds of eight
updates per sample. The single-matrix cases use one warmup step.
[Per-round times and allocations](../internal/benchcompare/leadership/evidence/m2-apollo-20261230/timings.csv)
label the original, intermediate and final implementations old, project
and par. Short samples vary with system load and pool reuse. Copy the
full-update benchmark file into revision `35fa06b2a` for the baseline.

```sh
fixtures=$(mktemp -d)
export GOMAXPROCS=8 CGO_ENABLED=0
GOAI_BENCH_APOLLO_EXPORT="$fixtures" go test ./nn -run '^$' -bench '^BenchmarkAPOLLOProjectedStep$' -benchtime 1x
go test ./nn -run '^$' -bench '^BenchmarkAPOLLO(Training|ProjectedStep|StepMulti8x512)$' -benchtime 8x -benchmem
.venv/bin/python internal/benchcompare/apollo_compare.py "$fixtures"
```

## GaLore and Q-GaLore on Apple M2 Pro, 2026-12-30

Between projection refreshes, the dense GaLore path reads gradients
directly and applies projected updates in rows or tiles. Q-GaLore retains
a separate FP64 weight buffer for its ordered stochastic rounding pass.
The Gram matrix calculation now computes one triangle for either orientation
and pairs opposite rows to distribute work. Physical M2 systems can use
the existing FP64 AMX tile kernel for compatible dimensions.

Median milliseconds per update, eight workers. The portable column measures
the direct projection loops before the Gram, AMX, parallel Adam and pooling
changes. The PyTorch column uses eager equations for this same update in
PyTorch 2.12.1, with the same basis and FP64 intermediates. It does not
measure an installed third-party GaLore optimizer.

| Weight shape | Rank | GoAI before | Portable | GoAI after | PyTorch | PyTorch time / GoAI time |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 4096 | 16 | 21.07 | 4.22 | 0.587 | 1.426 | 2.43× |
| 256 × 4096 | 128 | 113.82 | 26.36 | 1.292 | 2.018 | 1.56× |
| 4096 × 256 | 16 | 31.38 | 1.72 | 0.715 | 1.288 | 1.80× |
| 4096 × 256 | 128 | 187.81 | 12.39 | 1.466 | 1.731 | 1.18× |

The comparison uses FP32 weights and gradients, a fixed orthonormal Walsh
basis, FP64 moments, learning rate 0.001 and update scale 0.25. It times
the optimizer alone after one warmup step. For the last row, allocated
bytes per step fell from 25.36 MB to 0.17 MB. Pools may retain buffers of
up to 8 MiB each between steps. Allocation figures exclude retained memory.

A separate 128 × 1024 rank-16 test times initialization and four updates
including two basis calculations. GaLore took 9.32 ms versus 57.42 ms before.
Q-GaLore with quantization enabled took 20.74 ms versus 69.23 ms before.
These are GoAI-only comparisons. A first parallel moment loop changed the
last bit in the collapse test. Explicit rounding now preserves the serial
multiplication order. Tests compare ordered moments, both Gram orientations,
strided updates and individual projections at bit precision.

Go 1.27.5 darwin/arm64, seven interleaved rounds, eight iterations per
sample. [Timing and allocation samples](../internal/benchcompare/leadership/evidence/m2-galore-20261230/timings.csv)
label the original implementation base, portable projection go, all changes
except scratch pooling mom, and the final version pool. To reproduce the
baseline, copy the new benchmark file into revision `98fb11905`.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 go test ./nn -run '^$' -bench '^BenchmarkGaLore(Training|RefreshCycle)$' -benchtime 8x
.venv/bin/python internal/benchcompare/galore_compare.py
```

## CPU adapter training on Apple M2 Pro, 2026-12-30

PyTorch 2.12.1 eager ran the LoRA forward and backward pass in **81.7 µs**.
GoAI took **96.5 µs** with the existing Accelerate backend and **277.4 µs**
with the pure-Go CPU backend. GoAI still takes 18% longer with Accelerate.
The speedups below compare GoAI with its own baseline at `31fa94b10`.
There is no external comparison here for DoRA or NF4.

| Work per call | Before (µs) | After (µs) | Speedup | Allocated KiB before → after |
|---|---:|---:|---:|---:|
| DoRA construction | 3804.9 | 171.4 | 22.19× | 69 → 77 |
| QLoRA base reconstruction | 4488.2 | 236.2 | 19.00× | 12288 → 4097 |
| LoRA forward + backward | 1578.2 | 277.4 | 5.69× | 9794 → 569 |
| LoRA forward + backward, Accelerate | 444.4 | 96.5 | 4.60× | 4678 → 453 |
| QLoRA forward + backward | 6082.2 | 610.1 | 9.97× | 25253 → 4730 |
| QLoRA including input gradient | 6121.3 | 1015.5 | 6.03× | 25400 → 4894 |
| DoRA forward + backward | 6061.7 | 3767.1 | 1.61× | 33375 → 36097 |

The test uses one F32 layer with 16 tokens, 1024 input and output features,
rank 8, alpha 16, and NF4 block size 64 where applicable. Inputs, base and
nonzero adapters follow the same deterministic pattern on both implementations.
Each training call runs a fresh forward pass and differentiates with an all-ones
cotangent for the adapter parameters. Only the indicated row requests the
activation gradient. Optimizer updates and model construction are excluded.
The base reconstruction row isolates work included in every QLoRA forward.

`BackwardOnce` skips matrix products for unrequested inputs first encountered
at that operation. Earlier producers, gradient hooks and anomaly checks retain
their required gradients. NF4 decodes directly into fresh F32/F64 storage.
DoRA partitions columns across workers while keeping the row reduction order.
DoRA allocated more bytes in this run. The table reports total allocations per
call, which include backend scratch buffers and can vary with pool reuse.

Go 1.27.5, darwin/arm64, eight Go workers or eight PyTorch intra-op threads.
Medians of seven interleaved rounds, 250 ms per Go benchmark and 2000 steps
per PyTorch sample after warmup. To repeat, copy the two adapter benchmark
files into the baseline checkout and alternate baseline and current binaries
for each backend, then run one PyTorch sample per round. The standalone
Python command reports the median of seven samples.

```sh
CGO_ENABLED=0 go test ./nn -run '^$' -bench '^BenchmarkAdapterTraining$' -cpu 8 -benchtime 250ms
go test -tags blas ./nn -run '^$' -bench '^BenchmarkBLASAdapterTraining$/^LoRA$' -cpu 8 -benchtime 250ms
.venv/bin/python internal/benchcompare/adapter_compare.py
```

## Running

The compact CPU tile comparison records single and concurrent request throughput, complete logit agreement, prepared weight sizes and whole-process peak memory. [NEON, VNNI and AVX2 fallback qualification](../internal/benchcompare/leadership/evidence/tinyllama-cpu-compact-q6-20261204/README.md)

The native CPUQ8K worker comparison covers single-request decode and independent requests that share a model. The concurrent driver records total throughput, process CPU time per token, idle intervals and full-trace digests. [Worker scheduling measurements](../internal/benchcompare/leadership/evidence/tinyllama-cpu-workers-20261203/README.md)

The CPUQ8K revision comparison runs both GoAI builds against llama.cpp on the same weights and cache configuration. Its paired-build mode requires equality of every GoAI logit before retaining a timing sample. [Vector activation quantization measurements](../internal/benchcompare/leadership/evidence/tinyllama-cpu-vector-q8k-20261203/README.md)

The prepared CPU quantized-weight comparison rotates ordinary GoAI CPU, CPUQ8K and llama.cpp on the same host. It checks full vocabulary logits on four prompts and records whole-process peak memory separately. [Matched M2 Pro, x86-64 and Arm64 decode campaigns](../internal/benchcompare/leadership/evidence/tinyllama-cpu-q8k-20261203/README.md)

The TinyLlama CPU decode comparison uses identical token IDs, positions, trained quantized weights and float32 KV caches in GoAI and llama.cpp. [Timing, per-position output agreement and reproduction](../internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/README.md)

The native CPU comparison builds with cgo, `-tags blas` and `GOEXPERIMENT=simd`. It times GoAI's SIMD and BLAS backends, NumPy and PyTorch on shared float32 and float64 inputs. GoAI runs on Accelerate on macOS and the installed OpenBLAS on Linux. [38 workloads, comparison driver and recorded environments](../internal/benchcompare/leadership/evidence/native-blas-20261203/README.md)

The float64 CPU matrix comparison covers transposed and padded weights, both input gradients, contiguous controls, and one-worker and full-host limits. The experiment retains all six interleaved campaigns on each host. [M2 Pro, EPYC and Neoverse measurements and reproduction](../internal/benchcompare/leadership/evidence/cpu-f64-transposed-20261203/README.md)

The [2026-09-11 CPU attention backward experiment](../internal/benchcompare/leadership/evidence/m2-cpu-attention-20260911/README.md)
retains the original runtime. Its causal dK/dV pruning prototype passed the
44-case frozen-current numeric oracle, but the first longer confirmation
failed the sequence-256 significance gate (p=.535) and increased whole-GPT
allocations (2,744 to 2,750, p=.005). Sequence 512 improved in that campaign,
but the complete promotion contract did not pass. The remaining two planned
confirmations were not run after this conservative stop for failure; no
replacement samples or relaxed thresholds are used. The public fixture keeps
all 288 pilot and confirmation samples, including excluded warmups, plus a
clearly withdrawn source patch. Binaries, full captures and private references
remain local. The portable CPU benchmarks and hard native oracle CI gate stay;
no runtime, model-speedup or external leadership claim is promoted.

The [2026-09-10 architecture-gated VJP pilot](../internal/benchcompare/leadership/evidence/m2-vjp-arch-qualify-20260910/README.md)
was inconclusive: all six targets failed significance, five missed their
minimum ratios, and within-arm sample ranges were 5.48–44.02%. The original
runtime is restored; only hard native correctness CI is retained. The public
fixture includes all 112 warmup and 112 retained samples, with no compiler
binaries, private documents or large local evidence archives. No speedup,
regression, or external leadership claim follows from this pilot.

The [2026-09-09 Go 1.27.1 rebuild evidence](../internal/benchcompare/leadership/evidence/go1271-toolchain-rebuild-20260909/README.md)
pins the source, compilers, frozen binaries, raw alternating pairs, and
confirmation run. It records no compiler speedup: an initial 22% parallel
MoE slowdown did not reproduce significantly in a longer focused campaign.
CI now reads the preferred Go 1.27.4 toolchain from go.mod. The module
continues to support callers using Go 1.27.1.

```sh
make bench                       # all benchmarks, CGO_ENABLED=0
go test ./backend/ref -bench .   # a single package
```

Inputs come from `internal/bench` with explicit seeds, so numbers are
reproducible across runs and machines.

## Matched GoAI, llama.cpp, PyTorch and MLX dense inference, 2026-12-03

The official llama.cpp F32 converter and GoAI agreed on all 134,515,008
SmolLM2 parameters. GoAI had the lowest median for all ten measured
workloads on M2 Pro. The C++ worker exercised both automatic and disabled
Flash Attention with float32 KV through the public llama.cpp API.
[Eight campaigns, close results and logit differences](../internal/benchcompare/leadership/evidence/m2-smollm2-f32-incumbents-20261203/README.md).

## Direct float32 cache writes on Metal, 2026-12-03

SmolLM2-135M-Instruct prefill at 128 tokens fell from 14.775 to
9.237 ms on M2 Pro, against 13.216 ms for MLX. Appending 64
tokens after 128 cached tokens took 8.905 ms.
[Eight campaigns, float32 cache bounds and exact logit checks](../internal/benchcompare/leadership/evidence/m2-f32-prefill-kv-20261203/README.md).

## Float32 matrix multiplication and dense SmolLM2 on M2 Pro, 2026-12-03

GoAI led 63 of 67 matched matrix comparisons against PyTorch MPS and MLX.
Float32 SmolLM2-135M-Instruct generated 217.6 tokens/s,
up from 93.3. MLX measured 178.2.
[Eight campaigns, timing boundaries and numerical checks](../internal/benchcompare/leadership/evidence/m2-dense-matmul-20261203/README.md).

## Short-context decode and full TinyLlama comparison on M2 Pro, 2026-12-03

64-token generation from an empty f16 cache rose from 184.4 to
195.9 tokens/s. llama.cpp measured 185.2.
With fast cached attention enabled, GoAI led 19 of 19 workload medians.
The short-context decoder matched every tested logit in both cache precisions.
[Eight campaigns, all 19 workloads and numerical checks](../internal/benchcompare/leadership/evidence/m2-short-decode-20261203/README.md).

## Opt-in cached attention on M2 Pro, 2026-12-03

Appending 256 tokens after a 1,536-token TinyLlama prefix reached
1,963.0 tokens/s with fast cached attention, 1,633.1 with default
attention and 1,753.7 with llama.cpp. Fast mode changes the softmax
reduction order. All 1,344 replayed greedy tokens matched the default.
[Eight workloads, per-vector accuracy and raw samples](../internal/benchcompare/leadership/evidence/m2-f16-cache-flash-20261203/README.md).

## Packed quantized SwiGLU on Apple M2 Pro, 2026-12-03

A 128-token TinyLlama prompt reached 2,261.7 tokens/s, up from
2,017.6. llama.cpp measured 2,008.1.
Appending 256 tokens after a 1,536-token prefix reached
1,633.2 tokens/s versus 1,755.3 for llama.cpp.
[All 19 workloads and numerical checks](../internal/benchcompare/leadership/evidence/m2-packed-ffn-20261203/README.md).

## Metal weight cache across repeated decoder loads, 2026-12-03

After two previous TinyLlama GPU decoder instances had been released in the
same process, a 64-token forward took 35.423 ms, down from 55.082 ms.
The updated decoder returned its weight-cache reservation at release.
[Model lifetimes, fingerprints and raw timings](../internal/benchcompare/leadership/evidence/m2-weight-reloads-20261203/README.md).

## Batched rotary embedding and f16 KV writes on M2 Pro, 2026-12-03

On a trained 64-token TinyLlama prompt, rotation, splitting and half-cache
writes took 0.130 ms of encoder time, down from 0.328 ms.
Complete prefill rose from 1,800.1 to 1,806.5 tokens/s.
llama.cpp measured 1,806.8 tokens/s in the same campaigns.
[Eight paired campaigns, GPU stages and parity](../internal/benchcompare/leadership/evidence/m2-rotary-cache-20261203/README.md).

## M2 matrix-unit attention and trained-model throughput, 2026-12-03

Explicit FlashMM evaluated 256 float32 queries over 1,536 cached tokens in
1.094 ms, down from 1.882 ms. The fastest MLX configuration took
1.220 ms. On TinyLlama-1.1B Q4_K_M the 2,048-token prompt reached
2,195.4 tokens/s versus 2,013.4 for llama.cpp. All trained-model
fingerprints matched the preceding build.
[Operator timings, model rates and numerical comparisons](../internal/benchcompare/leadership/evidence/m2-register-attention-20261203/README.md).

## Matched GoAI and MLX attention on Apple M2 Pro, 2026-12-03

Six rounds timed float32 causal grouped-query attention using the same inputs
in GoAI and MLX 0.32.5. For 256 queries over a 1,536-token prefix, GoAI’s
default Metal dispatch took 3.356 ms, explicit FlashMM took 1.883 ms, and
MLX took 1.219 ms with contiguous inputs. All outputs agreed with a float64
NumPy reference within 1.61e-7 absolute error.
[All nine shapes, samples and reproduction commands](../internal/benchcompare/leadership/evidence/m2-mlx-cached-attention-20261203/README.md).

## k-nearest-neighbor classification on M2 Pro, 2026-12-03

With 4,000 training rows, 20 features and 12 workers, GoAI predicted labels
for 512 held-out queries in 1.175 ms. The previous build took 1.921 ms and
scikit-learn 1.9.1 with automatic search took 1.889 ms. Including a fresh
fit gave 4.652 ms for GoAI and 2.163 ms for scikit-learn. The models agreed
on all labels and vote shares.
[Serial results, forced search methods and raw data](../internal/benchcompare/leadership/evidence/m2-knn-held-out-20261203/README.md).

A follow-up accelerated ball-tree construction. With 12 workers a fresh fit
and the 512 predictions took 1.948 ms for GoAI, 4.647 ms for the previous
build and 2.176 ms for scikit-learn auto. At one worker GoAI took
9.860 ms and scikit-learn auto took 3.855 ms.
[Construction, query controls and raw samples](../internal/benchcompare/leadership/evidence/m2-ball-tree-build-20261203/README.md).

A Darwin ARM64 SIMD build screened candidates with integer dot products and
ranked the survivors in float64. With one worker the same fit and prediction
took 2.427 ms for GoAI, 3.854 ms for scikit-learn auto and
9.545 ms for SciPy cKDTree with uniform votes. All labels and vote
shares matched. [Twelve-round comparison and geometry controls](../internal/benchcompare/leadership/evidence/m2-knn-dot-20261203/README.md).

Portable 64-bit Go also screens candidates using packed multiplication.
With one worker, fit plus 512 predictions took 3.648 ms on M2 Pro,
5.061 ms on Intel Xeon 6975P-C and 5.194 ms on Neoverse-N2.
scikit-learn auto took 3.857, 6.162 and 8.483 ms respectively.
[Three-host results, correctness and geometry controls](../internal/benchcompare/leadership/evidence/portable-knn-20261203/README.md).

## RBF SVC fit on Apple M2 Pro, 2026-12-02

GoAI and scikit-learn 1.9.1 (NumPy 2.5.5) fitted fresh binary RBF classifiers
on the same 4,000 × 20 float64 training set with scaled gamma, C=1 and
tolerance 0.001. GoAI scans packed working sets in sample order and computes
four independent distances together, visiting each sample’s features in the
original order. The SIMD fit took 79 steps and retained the same 42 support
vectors as the scalar control.

| Go 1.27.4 build | GOMAXPROCS | Previous GoAI | Updated GoAI | scikit-learn |
|---|---:|---:|---:|---:|
| Portable | 1 | 5.475 ms | 2.675 ms | 3.467 ms |
| Portable | 12 | 4.107 ms | 2.388 ms | 3.481 ms |
| ARM64 SIMD | 1 | 3.583 ms | 2.122 ms | 3.496 ms |
| ARM64 SIMD | 12 | 3.113 ms | 2.103 ms | 3.473 ms |

Each cell is the median of six batches of 40 complete fits after one warmup
batch. The three implementations rotated through the timing order. The
previous GoAI binaries used main at `2bc5836f` and the same Go compiler.
The Python fit uses single-threaded libsvm in every row. At one thread, the
portable build finished 23% sooner and the SIMD build 39% sooner than
scikit-learn. The machine ran macOS 27.0.1 with 32 GiB RAM and active
background services. These numbers apply to this dataset and fit configuration.

To reproduce, build the benchmark on both revisions with the same toolchain
and SIMD setting, then run the comparison once for each thread count.

```sh
GOTOOLCHAIN=go1.27.4 CGO_ENABLED=0 GOEXPERIMENT=simd go test -c -o /tmp/classic.test ./classic
GOMAXPROCS=1 .venv/bin/python testdata/bench_svc_fit.py /tmp/classic.test --baseline /tmp/classic-old.test
```

Omit `--baseline` for a two-way comparison. Use `GOEXPERIMENT=` for the
portable build and `GOMAXPROCS=12` for the parallel run.

## Short grouped QKV on M2 Pro, 2026-12-03

At 32 prompt tokens, TinyLlama-1.1B Q4_K_M improved from 22.960 to
21.992 ms in alternating GoAI builds. Five live comparisons put GoAI at
1,458.5 tokens/s and llama.cpp b12774 at 1,430.6 with f16 KV. GoAI led
all five runs at 16, 32, 256, 512, 1,024 and 2,048 tokens. llama.cpp had
the higher median at 64 and 128.
[All prompt lengths, cache setup and parity](../internal/benchcompare/leadership/evidence/m2-mixed-prefill-20261203/README.md)

## Paired-query cached attention on M2 Pro, 2026-12-03

Appending 256 tokens to a 1,536-token TinyLlama prefix improved from 1,298.1
to 1,584.4 tokens/s. The value-encoder GPU time fell from 68.080 to
31.444 ms. llama.cpp b12774 measured 1,753.3 tokens/s with the same weights
and f16 KV. The updated GoAI kernel improved all six append shapes in each of
five campaigns and matched every checked model logit and continuation token.
[Timings, controls and GPU attribution](../internal/benchcompare/leadership/evidence/m2-cached-values-20261203/README.md)

## Cached attention scores on M2 Pro, 2026-12-03

Appending 256 tokens after a 1,536-token prefix improved from 486.4 to
1,297.7 tokens/s on TinyLlama-1.1B Q4_K_M. llama.cpp b12774 measured
1,755.4 tokens/s with the same weights and f16 KV. Across six append shapes,
the GoAI speedups ranged from 1.13× to 2.67×. All final prompt logits and
1,344 greedy continuation tokens matched the previous build.
[Measurements, controls and precision checks](../internal/benchcompare/leadership/evidence/m2-cached-attention-20261203/README.md)

## Extending a cached TinyLlama prompt on M2 Pro, 2026-12-03

Appending 32 tokens after a 512-token prefix measured 833.8 tokens/s in
GoAI and 1,337.1 in llama.cpp b12774. Appending 256 after 1,536 measured
486.5 and 1,753.0 tokens/s, respectively. Both used the same Q4_K_M weights
and f16 KV. [All six shapes, accuracy checks and reproduction](../internal/benchcompare/leadership/evidence/m2-cached-prefill-20261203/README.md)

## Final-layer last-token prefill on M2 Pro, 2026-12-03

On TinyLlama-1.1B Q4_K_M, retaining one eight-row projection tile after the
last block's attention reduced 1,024-token prefill from 480.321 to 463.536 ms
on M2 Pro. Five live comparisons with llama.cpp b12774 and f16 KV put GoAI
ahead at 16, 256, 512, 1,024 and 2,048 tokens. llama.cpp had the higher
median at 32, 64 and 128 tokens. Both builds produced identical prompt and
following decode logits in 150 cases.
[Measurements, parity digests and reproduction](../internal/benchcompare/leadership/evidence/m2-final-layer-20261203/README.md)

## Short TinyLlama Metal prefill on M2 Pro, 2026-12-03

GoAI projects directly from Q4_K and Q6_K weights for eligible M2 prompts of
8–32 tokens. At 16 tokens, median synchronized prefill fell from 31.477 to
14.692 ms. Five live comparisons on TinyLlama-1.1B Q4_K_M with f16 KV put
GoAI at 1,089.7 tokens/s and llama.cpp b12774 at 1,002.0. At 32 tokens,
GoAI reached 1,361.5 tokens/s and llama.cpp reached 1,439.6.
[All prompt lengths, repeat measurements and reproduction](../internal/benchcompare/leadership/evidence/m2-short-prefill-20261203/README.md)

## TinyLlama Metal prefill on M2 Pro, 2026-12-02

For an initial prompt with f16 KV storage, the Metal decoder now rotates and
separates Q, K and V in one dispatch for homogeneous fused projections as
well as mixed projections. The attention kernel consumes contiguous f32 values
and the decoder stores K and V in its f16 cache.

Seven paired runs on physical M2 Pro alternated two Go 1.27.4 binaries using
the same TinyLlama-1.1B Q4_K_M weights. Each process warmed each prompt length
and timed five prefills. The table shows medians of the process medians.
Hashes over every final prompt logit and the following decode logits matched
across both builds at every tested length.

| Prompt tokens | Before | After | Latency reduction |
|---:|---:|---:|---:|
| 8 | 31.945 ms | 30.988 ms | 3.0% |
| 64 | 38.167 ms | 36.637 ms | 4.0% |
| 256 | 124.746 ms | 119.767 ms | 4.0% |
| 1024 | 497.892 ms | 480.279 ms | 3.5% |

A separate live comparison used llama.cpp v1.1.0 (b12774, `171527522`),
the same GGUF, Metal, f16 K/V, and synchronized forward passes from empty
contexts. Six llama-bench measurements bracketed six GoAI measurements per
shape. Sampling, prompt tokenization and host-logit copies were outside the
timed boundary. Both engines used synthetic token IDs. These are medians from
one shared desktop session.

| Tokens per second | GoAI | llama.cpp |
|---|---:|---:|
| Decode 64 tokens | 186.2 | 185.9 |
| Prefill 64 tokens | 1728.4 | 1802.0 |
| Prefill 256 tokens | 2131.4 | 2137.7 |
| Prefill 1024 tokens | 2145.3 | 2146.9 |

The 64-token prefill still trails llama.cpp. The other three differences were
below 0.3% in this run. Put `llama-bench` on PATH and run the live comparison.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/tinyllama.gguf go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$' ./nlp/gpu
```

## CPU worker barrier reuse on M2 Pro, 2026-12-02

Parallel CPU operations now recycle their completion barrier in a bounded cache.
A Go 1.27.4 allocation profile of 1,024 Softplus calls previously recorded one
24-byte barrier per call. Workers finish their final update before the caller
can recycle the barrier. A preliminary sync.Pool implementation cut allocation
counts but raised the byte medians on the activation controls. A bounded cache
retains the barriers across garbage collections.

The table reports seven interleaved before/after process medians after a
separate warmup pair, 300 ms per cell, CGO disabled, GOEXPERIMENT=simd and
GOMAXPROCS=12. Each of the five workloads saved one allocation per operation.

| Benchmark | Before | After | Median B/op change |
|---|---:|---:|---:|
| SiLU backward F64 256K | 272.7 µs | 272.4 µs | −23 |
| Multiply F64 256K | 106.2 µs | 104.7 µs | −25 |
| Sigmoid F64 64K | 104.9 µs | 100.8 µs | −24 |
| Softplus F64 256K | 282.9 µs | 284.4 µs | −21 |
| F32 GEMM 512³ | 266.7 µs | 267.7 µs | −957 |

The timings include normal desktop background activity. The byte difference for
GEMM includes allocation variability elsewhere in that operation. Reproduce
from either revision using the command below.

```sh
GOMAXPROCS=12 CGO_ENABLED=0 GOEXPERIMENT=simd go test -run '^$' -bench '^(BenchmarkSiLUBackwardF64_256K_cpu|BenchmarkSoftplusF64_256K_cpu|BenchmarkSigmoidF64_64K_cpu|BenchmarkMulF64_256K_cpu|BenchmarkGEMM_F32_512_gflops)$' -benchmem -benchtime=300ms -count=7 ./backend/cpu
```

## Repeated diffusion mask counts, 2026-12-03

A 16-token, 64-round schedule visits only 16 distinct denoiser inputs.
On M2 Pro at four threads, portable greedy generation fell from 20.748 to
5.023 ms and stochastic generation from 46.092 to 11.520 ms. The latter
preserves the sampler's RNG state, including XTC choices. The gain applies
when the requested schedule repeats mask counts.
[Other schedules, SIMD results and allocation measurements](../internal/benchcompare/leadership/evidence/m2-diffusion-schedule-20261203/README.md)

## Float64 masked diffusion on M2 Pro, 2026-12-03

For 32 generated tokens in eight rounds, the best observed 4,096-vocabulary
latencies were 2.549 ms for GoAI and 2.705 ms for PyTorch 2.15.0 eager CPU,
both at four threads. At vocabulary 32,768, GoAI measured 7.510 ms at eight
threads and PyTorch measured 11.065 ms at seven. PyTorch led both one-thread
cases. GoAI led both cases at every setting from two through twelve threads.
The Go measurements used the ARM64 SIMD build and matched the PyTorch token IDs.
[All thread counts, portable controls and precision checks](../internal/benchcompare/leadership/evidence/m2-diffusion-cpu-20261203/README.md)

## Masked-diffusion generation on M2 Pro, 2026-12-02

This CPU workload generates 32 tokens in eight greedy rounds with a seeded
one-layer float64 model, width 32 and four attention heads. GoAI now projects
only the masked positions, reuses the first round’s logits when the backend
supports caller-owned outputs, and scores independent greedy rows in parallel.
Stochastic draws retain their original order.

| Vocabulary | Previous portable GoAI | Updated portable GoAI | Before → after bytes/generation |
|---:|---:|---:|---:|
| 4,096 | 13.97 ms | 4.40 ms | 24.49 MB → 2.93 MB |
| 32,768 | 86.23 ms | 12.55 ms | 182.31 MB → 10.26 MB |

These are medians of seven alternating process pairs after a warmup pair with
Go 1.27.4, CGO disabled and GOMAXPROCS=12. The comparison below separately
swept the ARM64 SIMD build and PyTorch 2.15.0 eager CPU on the same weights.
PyTorch uses a packed QKV projection, scaled dot-product attention, masked-row
projection and reusable logits. Both PyTorch confidence calculations generated
the same token IDs as GoAI. The table gives the faster PyTorch median at each
thread count. Each median covers six order-balanced batches of ten generations.

| Threads | GoAI 4,096 | PyTorch 4,096 | GoAI 32,768 | PyTorch 32,768 |
|---:|---:|---:|---:|---:|
| 1 | 6.345 ms | 3.414 ms | 39.733 ms | 21.128 ms |
| 4 | 3.366 ms | 2.718 ms | 14.024 ms | 11.623 ms |
| 8 | 3.488 ms | 3.641 ms | 10.383 ms | 11.294 ms |
| 12 | 3.427 ms | 4.415 ms | 11.381 ms | 12.466 ms |

At each implementation’s best tested thread count, PyTorch led for the
4,096-token vocabulary and GoAI led for 32,768. Run the comparison once per thread count.

```sh
CGO_ENABLED=0 GOEXPERIMENT=simd go test -c -o /tmp/nlp.test ./nlp
GOMAXPROCS=8 .venv/bin/python testdata/bench_diffusion_torch.py /tmp/nlp.test
```

## Short, wide float64 matrix multiplication on ARM64

For four to seven input rows, GoAI can use one four-row NEON tile and handle
the remaining rows within the same column ranges. With 8–64 reduction terms,
at least 256 output columns and more than one Go worker, each worker reads its
columns of B directly. This avoids packing B for a second row tile that the
shape does not have. The tile and remaining rows accumulate in ascending
reduction order.

Public `backend.Execute` medians in microseconds on Go 1.27.4:

| M × K × N | M2 Pro, 8 workers before → after | Linux Neoverse-N2, 4 workers before → after |
|---|---:|---:|
| 4 × 64 × 1024 | 22.2 → 17.4 | 45.2 → 35.5 |
| 4 × 32 × 32769 | 363.9 → 134.9 | 693.6 → 307.7 |
| 6 × 64 × 4096 | 398.3 → 92.6 | 336.9 → 173.0 |
| 7 × 32 × 32769 | 1019.2 → 369.5 | 1650.5 → 578.4 |

Six alternated process pairs followed one warmup pair. The six target shapes
improved on both machines. The one-thread timings retained the original
dispatch and were within 2% on M2 Pro. The Linux four-thread control with one
reduction term measured 3.5% slower in this sweep and was outside the new
dispatch. The [native Linux comparison](https://github.com/jxsl13/goai/actions/runs/46987984910)
includes the environment, exactness tests and every measurement.

On the M2 Pro the eight-worker 32,768-vocabulary diffusion generation benchmark
went from 10.175 to 9.850 ms in a separate six-pair comparison. Benchmark the
matrix operation directly with this command.

```sh
GOMAXPROCS=8 CGO_ENABLED=0 GOEXPERIMENT=simd go test -run '^$' -bench '^BenchmarkShortWideF64MatMul$' -benchmem -count=6 ./backend/cpu
```

## Full comparison matrix — every variant vs the industry (§T606)

> **In plain terms:** the tables below put every GoAI backend variant next to
> the mainstream Python stacks measured **on the same machine**, so you can see
> exactly where this library stands — including where it is still behind.

Method: identical shapes and seeds, one warm-up before timing, 30 iterations,
Apple M-series (darwin/arm64), macOS; Python side is numpy 2.5.1 and
torch 2.12.1 (`torch-mps` = torch on Apple's Metal Performance Shaders GPU
backend; `GFLOP/s` = billions of floating-point operations per second, higher
is better; `tok/s` = generated tokens per second). Regenerate with:

```sh
make bench-compare bench-python > /tmp/bench.txt
go run ./internal/benchcompare/rendertables /tmp/bench.txt
```

Variants: `goai-ref` is the plain readable reference (numerical truth, not
speed), `goai-cpu` the optimized pure-Go CPU backend, `goai-metal`/`goai-vulkan`
the GPU backends (Metal via Apple's GPU API; Vulkan via MoltenVK, a layer that
runs Vulkan on Metal).

| Workload | goai-ref | goai-cpu | goai-metal | goai-vulkan | industry (same box) |
|---|---|---|---|---|---|
| Conv2D/n8c16hw32 | 353.50 ms (0.2136 GFLOP/s) | 2.41 ms (31.37 GFLOP/s) | 853.9 µs (88.41 GFLOP/s) | 551.0 µs (137.0 GFLOP/s) | torch-cpu: 621.12 GFLOP/s; torch-mps: 2418.93 GFLOP/s |
| Conv2D/n8c64hw56 | 8.74 s (0.2116 GFLOP/s) | 35.87 ms (51.57 GFLOP/s) | 2.60 ms (711.7 GFLOP/s) | 4.55 ms (406.4 GFLOP/s) | torch-cpu: 621.12 GFLOP/s; torch-mps: 2418.93 GFLOP/s |
| FlashAttn | 767.25 ms | 25.89 ms | 10.77 ms | 12.19 ms |  |
| GPTForward | — | 224.69 ms (1139 tok/s) | 30.49 ms (8396 tok/s) | 42.52 ms (6020 tok/s) |  |
| GPTTrainingStep | — | 1.05 s (244.9 tok/s) | 88.66 ms (2887 tok/s) | 130.52 ms (1961 tok/s) |  |
| LayerNorm | 72.92 ms | 6.79 ms | 1.77 ms | 1.79 ms |  |
| LayerNormBackward | 175.48 ms | 23.74 ms | 2.52 ms | 2.43 ms |  |
| MHABackward | 2.73 s | 45.27 ms | 3.05 ms | 4.83 ms |  |
| MHAForward | 795.20 ms | 20.56 ms | 1.78 ms | 1.78 ms | torch-cpu: 0.71 ms/op; torch-mps: 0.42 ms/op |
| MatMul/1024 | 6.96 s (0.3083 GFLOP/s) | 31.71 ms (67.72 GFLOP/s) | 1.56 ms (1376 GFLOP/s) | 3.69 ms (581.4 GFLOP/s) | numpy-cpu: 2653.45 GFLOP/s; torch-cpu: 2684.50 GFLOP/s; torch-mps: 4170.66 GFLOP/s |
| MatMul/256 | 108.04 ms (0.3106 GFLOP/s) | 760.1 µs (44.15 GFLOP/s) | 409.6 µs (81.92 GFLOP/s) | 493.5 µs (68.00 GFLOP/s) | numpy-cpu: 2653.45 GFLOP/s; torch-cpu: 2684.50 GFLOP/s; torch-mps: 4170.66 GFLOP/s |
| MatMul/512 | 862.64 ms (0.3112 GFLOP/s) | 4.50 ms (59.61 GFLOP/s) | 659.0 µs (407.3 GFLOP/s) | 1.03 ms (261.0 GFLOP/s) | numpy-cpu: 2653.45 GFLOP/s; torch-cpu: 2684.50 GFLOP/s; torch-mps: 4170.66 GFLOP/s |
| RMSNorm | 70.74 ms | 4.27 ms | 1.68 ms | 1.73 ms |  |
| RMSNormBackward | 118.76 ms | 18.19 ms | 2.30 ms | 2.28 ms |  |
| Retention | 88.90 ms | 10.57 ms | 10.98 ms | 10.92 ms |  |
| RetentionBackward | 320.93 ms | 25.29 ms | 20.22 ms | 20.31 ms |  |
| Softmax | 77.51 ms | 7.76 ms | 1.73 ms | 1.76 ms |  |

**Read the `goai-cpu` MatMul rows in context — they understate goai's real CPU
matmul by ~32×.** That column is the DEFAULT build's pure-Go backend (no cgo, no
`GOEXPERIMENT=simd`), which is a correctness/portability baseline, not goai's
fastest CPU path. goai also ships an AMX + Apple-Accelerate f32 GEMM behind
`GOEXPERIMENT=simd` (ADR-0026/0027/0028, §T658). Measured fresh on this M2 Pro
(2026-07-20, F32 MatMul/1024):

| engine | GFLOP/s | vs torch-cpu |
|---|---|---|
| **goai-simd** (`GOEXPERIMENT=simd`, cgo) | **2195** | **89%** |
| numpy-cpu | 2545 | 103% |
| torch-cpu | 2464 | 100% |
| torch-mps | 4339 | 176% |

So goai's real CPU f32 matmul sits at ≈89% of torch-cpu and ≈86% of numpy — i.e.
at the shared **Apple-Accelerate/BLAS ceiling** (all three ultimately call
Accelerate; the residual is dispatch/measurement, not algorithm). The `67.72`
in the table is the pure-Go column, NOT the number to compare against torch. The
per-shape AMX-vs-Accelerate breakdown is in the AMX GEMM section below. (F64 stays
at ≈64 GFLOP/s: Accelerate's `cblas_sgemm` is f32-only, so f64 uses the AMX/pure-Go
path — the f64 pure-Go column is representative there.)

**The same caveat applies to `goai-cpu` MHA** (and any GEMM-backed op): the
`goai-cpu` column is the pure-Go default, but MHA routes its two per-head matmuls
(QKᵀ, A·V) through the simd `gemmF32` under `GOEXPERIMENT=simd`
(`backend/cpu/mha.go`). Measured fresh on this M2 Pro (2026-07-20, single-head
512×512 forward):

| MHA forward | ms | vs torch-cpu |
|---|---|---|
| goai-cpu (pure-Go) | 9.30 | 23× |
| **goai-simd** | **1.28** | **3.1×** |
| torch-cpu (manual softmax) | 0.409 | 1.0× |
| torch-cpu (fused SDPA) | 0.645 | 0.6× |
| torch-mps | 0.212 | — |

So the simd path is ≈7× faster than pure-Go and brings goai within ≈3× of
torch-cpu — not the ≈23× the pure-Go column implies. The residual (vs matmul's
≈1.1×) is goai computing QKᵀ → softmax → A·V as separate ops with intermediate
materialization, where torch fuses; the two GEMMs themselves are at the Accelerate
ceiling. Read every compute row's `goai-cpu` cell as the portable baseline, not
goai's fastest CPU path.

The 2418.93-GFLOP/s torch-mps Conv2D figure above is a historical
GPU-resident, pipelined measurement (one synchronization after 30 iterations);
it is not contract-equivalent to `backend.Execute`, which transfers and
synchronizes every call. Under the same per-call transfer+sync contract
(§T659), the small Conv2D measured 253 GFLOP/s in GoAI versus 133 GFLOP/s in
torch-mps (1.9× faster). Keep the historical number for reproducibility, but
do not interpret the difference as a Conv2D-kernel gap.

| Decode workload | variant | rate |
|---|---|---|
| LlamaDecode | batched-metal | 263.1 tok/s |
| LlamaDecode | batched-vulkan | 245.0 tok/s |
| LlamaDecode | per-op-metal | 160.3 tok/s |
| LlamaDecodeLongContext | batched-metal | 71.56 tok/s |
| LlamaDecodeLongContext | batched-vulkan | 66.84 tok/s |
| LlamaPrefill | sequential-metal | 276.9 tok/s |
| LlamaPrefill | stepn-metal | 11068 tok/s |

### Incremental prompt-prefix reuse (§T873)

`Llama.PrefillAppend` retains an already computed contiguous prompt KV cache and
processes only the new suffix as one rectangular causal batch. This is the
single-request compute seam behind RadixAttention/automatic prefix caching; it
does not include a multi-request radix tree or serving scheduler.

Same-model A/B on Apple M2 Pro, Pure-Go reference backend, 96 shared tokens plus
8 new tokens, deterministic 3-layer GQA Llama, 20 iterations × 3 runs:

| path | time/op range | median | bytes/op |
|---|---:|---:|---:|
| Full 104-token prefill | 1.90–2.02 ms | 1.94 ms | 1,059,866 |
| Reuse 96, append 8 | 266–276 µs | 272 µs | 155,160 |

That is a median **7.13× latency win** and **6.83× fewer allocated bytes**.
The permanent benchmark is `BenchmarkLlamaPrefillAppendSharedPrefix`; setup of
the shared prefix is outside the append timer, matching the repeated-query use
case. Bit-exact chunk/full parity gates the optimization independently of timing.

### Automatic single-slot prefix matching (§T874)

`LlamaPrefixCache` adds the stateful policy immediately above `PrefillAppend`: each
complete prompt is compared with the preceding prompt, the ordinary KV cache is
truncated to their exact longest common token prefix, and only the suffix is appended.
It returns `[1,vocab]` next-token logits and an explicit reuse count. Identical prompts
reuse 100%; a strict shortening deliberately recomputes only its last token because the
slot does not retain the much larger `[prompt,vocab]` logits tensor.

Same machine and model geometry as the T873 measurement, now alternating two complete
104-token prompts with an identical 96-token prefix, 20 iterations × 3 runs:

| path | time/op range | median | bytes/op median |
|---|---:|---:|---:|
| Full 104-token prefill | 1.92–2.74 ms | 2.11 ms | 1,059,876 |
| Automatic LCP reuse 96 | 254–264 µs | 256 µs | 157,152 |

The medians are an **8.25× latency win** and **6.74× fewer allocated bytes**.
`BenchmarkLlamaPrefixCacheSharedPrefix` is the permanent A/B. The manager is a
sequential single slot and is not concurrency-safe; these numbers do not claim a
multi-request radix tree, LRU policy, paging, cache isolation, or serving scheduler.

### Salt-isolated multi-slot prefix reuse (§T875)

`LlamaPrefixPool` retains a bounded LRU of complete prompt states. A compressed token
radix index is separate for every cache salt, so lookup traverses one request path and
separate trust groups cannot observe or reuse one another's hits. A non-exact hit copies
the best contiguous K/V prefix into a new slot before appending its suffix; an exact hit
returns the protected stored final-logit row. This gives transactional error behavior
and leaves source entries immutable.

Apple M2 Pro, Pure-Go reference backend, two alternating 104-token prompts with 96
shared tokens, deterministic 3-layer GQA Llama, 20 iterations × 3 runs:

| path | time/op range | median | bytes/op median |
|---|---:|---:|---:|
| Full 104-token prefill (current) | 1.94–2.09 ms | 1.94 ms | 1,059,869 |
| T874 single-slot truncate+append 8 (current) | 262–267 µs | 263 µs | 157,152 |
| T875 one-slot copy 96+append 8, before recycling | 272–277 µs | 275 µs | 234,064 |
| T876 recycled one-slot copy 96+append 8 | 261–268 µs | 261 µs | 162,479 |
| T877 recycled direct-copy miss 96+append 8 (current) | 262–278 µs | 266 µs | 161,808 |
| T878 radix-indexed miss 96+append 8 (current) | 259–270 µs | 262 µs | 161,808 |
| T878 two-slot exact hit 104 (current) | 454–519 ns | 479 ns | 1,208 |

Recycling the last evicted row-buffer storage cut miss allocation bytes by **30.6%**
and allocations from 562 to 520 versus T875. Direct prefix copy lowers that further
to 161,808 bytes and 508 allocations. Its current end-to-end median is within the
historical run-to-run range and only **1.0% latency** over the current destructive
single-slot path. Once both prompts are resident, the exact-hit median is about
**4,220× below full-prefill latency**; that large ratio
specifically describes repeated exact prompts and is not a general miss claim.
`BenchmarkLlamaPrefixPoolRepeatedPrompts` is the permanent benchmark.

The copy primitive is isolated by `BenchmarkLlamaCachePrefixCopy` with a 32-layer,
96-row cache, 100 iterations × 3 runs:

| path | time/op range | median | bytes/op | allocs/op |
|---|---:|---:|---:|---:|
| T876 source Slice + append | 25.8–28.9 µs | 27.9 µs | 22,344 | 259 |
| T877 direct `rowBuf.CopyPrefix` | 19.3–21.0 µs | 20.1 µs | 15,176 | 131 |

That is a **1.38× latency win**, **32.1% fewer bytes**, and **49.4% fewer
allocations** in the layer-scaled copy seam. Exact-value, storage-retention, and
source-immutability tests cover every supported row-buffer dtype.

T878 isolates policy lookup with 1,024 complete 256-token slots sharing 192 tokens,
1,000 iterations × 3 runs. Both rows include the selection and successful MRU touch:

| policy | time/op range | median | bytes/op | allocs/op |
|---|---:|---:|---:|---:|
| T875–T877 linear slot scan + timestamp | 79.5–101.6 µs | 81.2 µs | 0 | 0 |
| T878 compressed-radix lookup + intrusive-LRU touch | 272.5–286.6 ns | 276 ns | 0 | 0 |

The indexed path is **294× faster** at this bounded high-capacity workload. A
1,200-operation randomized differential gate pins every result against the old scan,
and recycled radix nodes avoid adding allocations to the real miss path.
`BenchmarkLlamaPrefixPoolLookup` is the permanent policy A/B.

The radix tree is an index over whole contiguous prompt slots, not a tree of KV
storage. The pool therefore still does not claim physical KV sharing, block-level
eviction, RadixAttention, paging, reference counts, concurrent scheduling, or
multi-process serving.

| Python stack workload | numpy-cpu | torch-cpu | torch-mps |
|---|---|---|---|
| Conv2D/8x16x32sq_k3 | — | 621.12 GFLOP/s | 2418.93 GFLOP/s |
| MHAForward/512x8x64 | — | 0.71 ms/op | 0.42 ms/op |
| MHAFwdBwd/512x8x64 | — | 2.26 ms/op | 1.15 ms/op |
| MatMul/1024 | 2653.45 GFLOP/s | 2684.50 GFLOP/s | 4170.66 GFLOP/s |
| MatMul/256 | 981.68 GFLOP/s | 989.00 GFLOP/s | 486.97 GFLOP/s |
| MatMul/512 | 2141.68 GFLOP/s | 2172.86 GFLOP/s | 1328.09 GFLOP/s |


### Conv2D fused implicit-GEMM on Vulkan (§T620, rung 1)

The Vulkan Conv2D was lowered as im2col (materialize the column matrix to global
memory) → tiled GEMM → scatter. The `col` write+read is the bottleneck (§T620).
The fused `conv_igemm.comp` kernel instead gathers `X` directly in the tiled-GEMM
tile load — no `col` buffer, one dispatch. Same-machine A/B
(`BenchmarkVulkanConv2D`, n8c16hw32 f32 k3, 100×3):

| path | GFLOP/s | Δ |
|------|---------|---|
| im2col + tiled GEMM (old) | ≈68 | — |
| fused implicit-GEMM (§T620) | ≈83.5 | +≈20–23% |

Correctness is bit-checked vs the CPU reference (`TestVulkanConv2DCrossReference`,
5 shape cases). NOTE: absolute numbers here are ≈2× below the healthy-machine
baseline (137 GFLOP/s, §T606 matrix above) because of transient local GPU
degradation (§B55) — the **same-machine relative delta** is the signal, not the
absolute. A naive single 30× run first read 67.55 and looked like a regression;
the paired same-machine A/B corrected that (verify-don't-assume).

**Rung 2 (vec4-coalesced gather):** giving each thread NB=4 output columns and
gathering the B panel as a contiguous vec4 (one 16-byte load) on the stride-1
fast path adds another ≈7% (≈80→≈87.5 GFLOP/s, tightly-interleaved same-machine
A/B). fp16 was measured-and-skipped: this kernel is latency/occupancy-bound
(≈6 GB/s « the M2 Pro's ≈200), not bandwidth-bound, so half-precision has no
bottleneck to relieve.

**Metal took a different path.** A hand-tiled fused kernel on metal was measured
≈1.7× *slower* than im2col+MPS (MPS's tuned GEMM can't be matched by a hand-written
kernel), so custom lowering is the wrong lever there. The win instead is Apple's
**native MPSGraph convolution2D** — the same tuned primitive torch-mps calls, which
picks implicit-GEMM/Winograd internally. Swapping the im2col→MPSMatrixMultiplication
path for MPSGraph conv (same-machine A/B, 100×4):

| shape | im2col+MPS | native MPSGraph | Δ |
|---|---|---|---|
| n8c16hw32 k3 | ≈189 GFLOP/s | ≈216 GFLOP/s | +14% |
| n8c64hw56 k3 | ≈787 GFLOP/s | ≈1850 GFLOP/s | 2.35× |

On the compute-bound shape that closes the torch-mps gap (≈2418 GFLOP/s) to ≈1.3×,
from ≈3.6×. Correctness stays within a documented 2× cross-tolerance (MPSGraph uses
a different f32 reduction order). The vulkan fused+vec4 kernel, the metal MPSGraph
switch, and these findings are §T620.

At equal synchronous transfer semantics (§T659), the small-shape comparison is
253 GFLOP/s here versus 133 GFLOP/s in torch-mps. The ≈2418 number is useful as
a pipelined/GPU-resident ceiling, not as a like-for-like kernel comparison.


### MPSGraph attention prefill on Metal (§T621, experiment — opt-in)

The Metal attention prefill (sq==sk, window==0) default runs `mtl_mha_mps`: a
per-head loop of `MPSMatrixMultiplication` (Q·Kᵀ) → custom softmax kernel →
`MPSMatrixMultiplication` (P·V), sharing one `[seq,seq]` scratch, so the heads are
serialized. `mtl_mha_mpsgraph` instead builds ONE cached `MPSGraph` (reshape →
transpose → batched matmul QKᵀ → +causal −∞ mask → fused softmax → batched matmul
P·V → transpose back) that runs **all heads in a single graph** — Apple's native
graph compiler picks the schedule. Manual matmul/softmax graph (macOS 12.3+), not
the macOS-15 `scaledDotProductAttention` primitive, so it runs on-OS. Tightly
interleaved same-machine A/B (`BenchmarkMHA[MPSGraph]_512x8x64_metal`, seq=512
heads=8 dk=64 causal, 1000×, 5 rounds; MPSGraph won **every** round):

| path | µs/op | GFLOP/s | Δ |
|------|-------|---------|---|
| custom per-head MPS (`mtl_mha_mps`, default) | ≈1417 | ≈379 | — |
| MPSGraph batched (`mtl_mha_mpsgraph`, §T621) | ≈1124 | ≈478 | **+≈26% (1.26×)** |

Correctness is cross-referenced vs the f64 Pure-Go reference
(`TestMetalMHAMPSGraphCrossReference`: mha/causal/GQA/MQA/attn-scale + the seq=512
shape) within the **same** `crossTol(dk+seq)` as the custom path — no tolerance
relaxation was needed. Absolutes are ≈2× below a healthy machine (§B55); the
same-machine relative delta is the signal.

The measurements above predate the shape-keyed graph cache. MPSGraph now
handles eligible prefill calls automatically. The first call for a new shape
pays the graph compilation cost, and later calls can reuse the cached graph.


### CPU kernel devirtualization (§T596/§T602 pattern, class-audit 2026-07-14)

Several optimized CPU kernels read and wrote every element through `f64at`/`f64set`
per-element closures (one indirect call per element, plus a float32↔float64 convert
for f32 tensors). Routing each hot kernel through a generic `[]T` core (`T =
float32|float64`) over the concrete storage slice lets the compiler inline every
access; f64 accumulation and the per-row operation order stay unchanged, so
reference parity holds within ulps. Same-machine A/B (CGO_ENABLED=0, ref+cpu only):

| kernel | before (closures) | after (generic `[]T`) | speedup |
|---|---|---|---|
| RMSNorm (2048²) | 4.42 ms | 1.26 ms | ≈3.5× |
| LayerNorm (2048²) | 6.85 ms | 1.83 ms | ≈3.7× |
| Softmax (2048² f32) | 7.71 ms | 5.82 ms | ≈1.33× |
| Retention fwd (512×64 f32) | 10.66 ms | 2.77 ms | ≈3.85× |
| Retention bwd (512×64 f32) | 24.12 ms | 5.69 ms | ≈4.25× |
| ReLU (1M f32) | 1.14 ms | 0.87 ms | ≈1.32× |
| SiLU (1M f32) | 2.00 ms | 1.43 ms | ≈1.40× |
| GELU (1M f32) | 2.12 ms | 2.00 ms | ≈1.06× |
| Neg (1M f32) | 0.37 ms | 0.22 ms | ≈1.68× |
| StopGradient (1M f32) | 0.37 ms | 0.17 ms | ≈2.14× |
| AvgPool2D (n8c64hw56 k3s2 f32) | 1.83 ms | 0.65 ms | ≈2.83× |
| MaxPool2D (n8c64hw56 k3s2 f32) | 2.83 ms | 1.74 ms | ≈1.63× |
| Conv2D fwd (im2col fill, f32) | 0.71 ms | 0.59 ms | ≈1.21× |

The unary **activations** (relu/silu/gelu) sat on the same closure path — `unOp(f
func(float64)float64)` called an indirect `f` per element plus a float32↔float64
round-trip; SiLU even nested a second closure (`x·sigmoid(x)`). Native per-op `[]T`
kernels remove that. These are **base ops** — every FFN in every layer runs an
activation — so the win compounds across the whole stack. GELU gains little (its
cost is `math.Erf`, an f64 transcendental, so the round-trip is inherent); relu/silu
gain most (little math, so the closure overhead dominated).

### L0 tensor-layer hot paths (the same anti-pattern, one level down)

The devirtualization sweep of the compute kernels missed a deeper layer: the L0
`tensor` operations everything is built on. `Contiguous()` (materialize a
transposed/permuted view — hit by every attention Q/K/V reshape), `Cast()` (the
F64↔F32 conversion every tensor pays to reach the f32-only GPU backends), and the
elementwise `broadcastContig` helper all walked the tensor **element by element**,
and each element called `Unravel(pos, shape)` — which **heap-allocates a fresh
`[]int` multi-index per element** — then read/wrote through the dtype-dispatching
`AtF64`/`SetF64`. Replacing that with a running multi-index whose source offset is
maintained **incrementally** (no per-element alloc) plus typed `[]T` access:

| L0 op | before | after | speedup |
|---|---|---|---|
| Cast (512² f64→f32, contiguous) | 2.65 ms | 0.16 ms | **≈17×** |
| broadcastContig (512→512², via mul) | 2.79 ms | 0.73 ms | ≈3.8× |
| Contiguous (512² transposed) | 1.72 ms | 0.58 ms | ≈3.0× |
| conv-backward grad scatter | (17% of op) | typed copy | ≈1.23× on the op |

`Cast` is the standout: it's on the hot path to every GPU op (F64 model → F32
kernels), and it was allocating one `[]int` per element (≈262 k allocs for a 512²
tensor). These are the **base of the base** — L0 ops that compound into every layer
above — so the win is stack-wide even though no model code changed. Guarded by
`BenchmarkContiguousStrided`/`BenchmarkCastF64toF32` (§V5).

The same closure pattern sat on the **CV path** — pooling read every window tap
through a `get`/`set` closure pair, and the conv im2col fill (forward and backward)
read `X`/`W`/`dO` through per-element closures. These are the base ops CNN layers
build on, so devirtualizing them lifts every CV model. AvgPool wins most (2.83×):
its inner loop is a pure sum over the window, so the closure indirection was almost
all of it. Conv gains ≈1.21× on the whole op (the im2col fill is memory-bound and
a minority of conv time — the blocked GEMM dominates and was already typed).

The wins scale with how closure-heavy the kernel's inner loops were: softmax's
per-element `exp` dilutes the closure overhead (small win), while retention's nested
score/aggregate loops call the accessor many times per output (largest win). After
this class-audit the only remaining `f64at`/`f64set` uses in `backend/cpu/` are
comments — every hot CPU kernel is devirtualized.

### BPE tokenizer merge — allocation-free byte-pair merge (§T625, 2026-07-14)

Tokenization is a base path in the same sense: it runs on every prompt, upstream of
all inference. `bpeMerge` (`nlp/bpe.go`) was the textbook-naive byte-pair merge — a
list of copied byte-slices, and on every candidate pair on every iteration it built
the merge-table key as `string(parts[i]) + string(parts[i+1])`: three string
allocations per pair, an O(L²) allocation load per piece of length `L`.

The fix is tiktoken's `byte_pair_merge` (§R33): keep only byte **offsets** into the
immutable piece and rank each pair with `ranks[string(piece[a:c])]`. The Go compiler
special-cases `m[string(byteSlice)]` — when the converted string is used only as a
map key it elides the allocation entirely — so the whole merge does **zero** map-key
allocations. The per-pair minimum is maintained incrementally (only the two
neighbours of a merge recompute their pair rank). The merge order (leftmost lowest
rank) and the final token boundaries are bit-identical, so encode parity is exact.

Same-session A/B (`BenchmarkBPEMergeNew` vs `…Naive`, a mixed natural-language / code
/ digit-run / CJK / URL corpus, interleaved ×3):

| | ns/op | B/op | allocs/op |
|---|---|---|---|
| naive scan (old) | 502 µs | 68656 | 2084 |
| offset merge (new) | 78.7 µs | 42456 | 601 |
| factor | **6.4×** | 1.62× | 3.47× |

Parity is locked by the real-tiktoken golden (`TestBPEEncodeParityTiktoken`), a new
piece-for-piece old-vs-new check (`TestBPEMergeNaiveParity`), and the existing
2.5M-exec round-trip fuzz — all green, CGO0 vet + full `nlp` suite green.

### BPE tokenizer throughput — pure-Go vs tiktoken's Rust (T882, 2026-07-20)

The merge above made GoAI's BPE allocation-free; T882 measures what that buys against
the industry incumbent. tiktoken (OpenAI's Rust-cored BPE) is timed on the **byte-for-byte
identical** corpus and vocab as `BenchmarkGPT2Encode`: the GPT-2 / r50k_base ranks, one
1,000,116-byte text. The fairness anchor is exact output equality — both tokenizers emit
the **same 237,208 tokens** (the committed golden `TestBPEEncodeParityTiktoken` already
pins GoAI's ids == tiktoken's ids piece-for-piece), so this is a like-for-like speed
comparison, not two different tokenizations.

Methodology: GoAI is the `go test -bench` average; tiktoken is best-of-9 from the committed
companion `internal/benchcompare/tokenizer_compare.py` (its most flattering measure, so the
ratios under-sell GoAI if anything). Single-threaded on both sides. M2 Pro, tiktoken 0.13.0,
Python 3.14.

| GPT-2 BPE, 1 MB | GoAI pure-Go | tiktoken (Rust core) | factor |
|---|---|---|---|
| Encode | ≈28.2 MB/s (6.7M tok/s) | 18.8 MB/s (4.5M tok/s) | **1.50× GoAI** |
| Decode | ≈470 MB/s (111M tok/s) | 392 MB/s (93M tok/s) | **1.20× GoAI** |

Prior to T882 the benchmark's doc comment *asserted* ≈23 vs ≈20 MB/s "measured 2026-07-16"
with a 216,511-token count — but that count is for a different corpus and neither side had
actually been timed against the other (§C3: an asserted comparison is not a measured one).
The real numbers are above.

The honest reading: tiktoken's Rust `byte_pair_merge` core is not slower than pure Go in
isolation — but tiktoken is consumed through a Python binding that materializes the
237k-token list, and that marshalling is part of every real Python caller's cost. GoAI hands
back a native `[]int32`. So the win is at the library-delivery boundary: an application in
the host language gets its tokens ≈1.5× faster from GoAI. tiktoken's `encode_ordinary` fast
path (no special-token scan) measures the same ≈18.9 MB/s, ruling out that scan as the cause.

### Classical ML fit vs scikit-learn — recorded-version scorecard (T881, B103, 2026-07-20)

The classical-ML scorecard (BENCHMARKS.md section 5) times GoAI's fit for six methods
against scikit-learn on an identical 4000x20 synthetic dataset that the Go harness
(`classic/perfcompare_test.go`) writes to a shared CSV, so both sides fit the exact same
rows. Until T881 the scikit-learn side ran only through an uncommitted ad-hoc script with
no recorded version -- so the comparison silently rotted as scikit-learn improved (B103).
T881 commits the reproducible companion `testdata/bench_sklearn.py` and a
`make bench-classic-python` target, and re-measures against recorded scikit-learn 1.9.0 /
numpy 2.5.1 on M2 Pro (best-of-5 fit each side, both reading the same CSV):

| Method | GoAI (ms) | sklearn 1 job | sklearn all cores | verdict |
|---|---|---|---|---|
| Gradient boosting (100) | 134 | 1,232 | -- | GoAI 9.2x |
| Random forest (100) | 80.8 | 271 | 96 | GoAI beats both |
| Gaussian naive Bayes | 0.42 | 0.66 | -- | GoAI 1.6x |
| Decision tree (depth 12) | 18.1 | 13.9 | -- | sklearn 1.3x |
| SVC (RBF) | 6.8 | 3.4 | -- | sklearn 2.0x |
| k-NN fit (k=5) | 4.5 | 0.27 | 0.27 | sklearn (fit-only) |

GoAI's own numbers reproduce the original scorecard exactly (GBM 137->134, forest
83.8->80.8, tree 18.0->18.1, SVC 6.9->6.8). What changed is the incumbent: scikit-learn
1.9.0's Cython decision-tree splitter and libsvm SVC are faster than the unrecorded
baseline the old table used, flipping "parity" and "1.2x behind" into sklearn 1.3x and
2.0x. This is the V13 lesson made concrete -- a cross-library number without a recorded
incumbent version is not reproducible and decays silently.

Two caveats keep the split fair to GoAI:

- The July k-NN table measured fitting. A December run also measured prediction on
  512 held-out rows. GoAI built a ball tree and scikit-learn 1.9.1 auto selected
  brute force. [Matched fit and query results](../internal/benchcompare/leadership/evidence/m2-knn-held-out-20261203/README.md).
- **Random forest is compared past scikit-learn's own parallelism.** GoAI's fit is
  GOMAXPROCS-parallel; even against `n_jobs=-1` (96 ms) GoAI's 80.8 ms is ahead on this box.

Net: GoAI decisively wins the compute-heavy ensembles (gradient boosting 9.2x, random
forest past scikit-learn's parallel fit) and naive Bayes, and runs a pure-Go CART and SMO
within 2x of scikit-learn's decades-tuned C cores on the single tree and RBF SVC -- an
honest split, dependency-free, now reproducible from committed artifacts.

### M2 ARM64 SVC RBF batched exponentials (T-01M0TFXRWJEZE, 2026-08-24)

With `GOEXPERIMENT=simd`, RBF SVC kernel columns now preserve the scalar
squared-distance accumulation order, stage completed distances directly in the final
column buffer, and evaluate one existing `ExpScaledF64` batch per parallel band. Default,
non-ARM64, and non-RBF routes retain the established scalar implementation.

Seven process-order-alternated frozen pre/post pairs ran 100 complete 4,000x20 fits per
process on Apple M2 Pro. The exact implementation-commit campaign is the release claim:

| SVC RBF fit | merged baseline | SIMD candidate | result |
|---|---:|---:|---:|
| median time | 5.048190 ms | 4.518638 ms | **1.1536x faster** |
| paired wins | 1/7 | 6/7 | candidate |
| median bytes/op | 1,620,155 | 1,620,116 | neutral |
| median allocations/op | 1,040 | 1,040 | unchanged |

A same-binary scalar control shows 1.3078x at GOMAXPROCS=12 and 1.3785x at
GOMAXPROCS=1, with unchanged allocation counts. The convergence gate preserves exactly
79 SMO steps and 42 support vectors; decision signs match, maximum absolute decision
delta is `3.3306690738754696e-15`, and repeated SIMD fits are bit-deterministic.

The shared host had continuous unrelated perfscan load: one of seven primary pairs lost
7.66%, and absolute samples varied by roughly 2x. The paired median is therefore an
internal M2 improvement signal, not an absolute latency or universal leadership claim.
On identical rows, GoAI's best fresh process is 4.71 ms versus scikit-learn 1.9.0 at
3.621500 ms, leaving GoAI 1.3006x behind the pinned libsvm incumbent. Batched or
decomposition SMO remains the next frontier. Raw pairs, executable hashes, commands,
versions, and the incumbent boundary are committed in
[`m2-svc-rbf-exp-20260824`](../internal/benchcompare/leadership/evidence/m2-svc-rbf-exp-20260824/README.md);
the generalized staging opportunity is [perfscan issue #899](https://github.com/jxsl13/perfscan/issues/899).

### M2 SVC SMO active-set status cache (T-01M0TMY9SGFS7, 2026-08-24)

The two ascending working-set scans now load exact cached `I_up` and `I_low`
bits instead of re-evaluating label and alpha-bound predicates for every row.
An accepted SMO step refreshes only the two changed entries. Alpha and the
error vector share one allocation, so the new status slice does not increase
allocations per fit.

Two reversed-start seven-pair campaigns ran 300 complete 4,000x20 RBF fits per
fresh process on Apple M2 Pro. Across the balanced 14-run set, the frozen
baseline and candidate medians are 6.701902 and 6.230004 ms: **1.0757x faster**,
with 10/14 paired wins. Median allocations remain 1,038/op; status storage adds
4,145.5 B/op at the medians. The original seven-pair gate independently clears
the 3% threshold at 1.0796x.

The exactness gate preserves 79 SMO steps, 42 support vectors, decision signs,
and the existing `3.3306690738754696e-15` maximum scalar/SIMD decision delta.
Shared-host variance remains high, so this is an internal improvement rather
than an absolute or cross-library claim. Raw samples, hashes, commands, and
claim limits are committed in
[`m2-svc-smo-status-20260824`](../internal/benchcompare/leadership/evidence/m2-svc-smo-status-20260824/README.md);
the generalized finite-state cache opportunity is
[perfscan issue #901](https://github.com/jxsl13/perfscan/issues/901).

### End-to-end GPT training step vs PyTorch (T883, 2026-07-20)

The op-level comparison (matmul/conv/MHA vs torch) existed, but the end-to-end training
step -- the workload that decides "can you actually train with this library" -- was never
A/B'd against torch. T883 adds it: one GPT training step (forward + cross-entropy +
backward, no optimizer update, matching the Go benchmark) at identical geometry (vocab
4096, ctx 256, dim 512, 8 heads, 6 layers, seq 256, batch 1, f32) on the same M2 Pro box.
GoAI numbers from `internal/benchcompare` BenchmarkGPTTrainingStep (GOEXPERIMENT=simd cpu,
Metal via cgo, Vulkan via MoltenVK); torch 2.12.1 from the committed companion
`testdata/bench_gpt_train_torch.py` (median of 12, warm-up excluded, MPS synchronized).

| Backend | GoAI (tok/s) | torch (tok/s) | gap |
|---|---|---|---|
| CPU | 2,257 (simd) | 5,058 (torch-cpu, 8 threads) | torch 2.24x |
| Apple GPU | 3,263 (Metal) | 12,904 (torch-mps) | torch 3.95x |
| Vulkan | 1,966 (MoltenVK) | -- | no torch Vulkan path |

torch is ahead on both, as anticipated. The root causes are the two already on the
BENCHMARKS.md losses table:

- **Apple GPU (3.95x):** GoAI's Metal training runs the autograd tape op-by-op -- every op
  is a command-buffer commit + wait (~0.27 ms dispatch floor), and a 6-layer fwd+bwd is
  hundreds of ops; torch dispatches one fused MPS graph and synchronizes once. GoAI's
  matmuls already call the same MPS kernels (benchmarking section 4), so the gap is
  dispatch + fusion, not raw GEMM. Recorder-izing the training tape buys only ~1.4x at
  seq 256 (T411, matmul-dominated) -- the residual ~3x is the MPS-kernel-tuning ceiling.
- **CPU (2.24x):** GoAI's f32 GEMM is at Accelerate/AMX parity, but a training step is more
  than GEMM -- torch fuses scaled-dot-product attention and its autograd backward, where
  GoAI runs separate NEON kernels (its CPU attention alone is 2.6x behind torch's fused
  SDPA). No-interpreter-overhead does not beat a decade of fused-kernel work.

Honest read: GoAI's decode inference is competitive-to-ahead, but the training step trails
torch 2-4x on this box -- fusion and MPS tuning, not a pure-Go penalty (the GEMM is at
parity). The lever is graph/kernel fusion on both backends. This is the first committed
GoAI-vs-torch end-to-end training measurement; run it with `make bench-gpt-train-python`
alongside the Go benchmark.

### Model-file load -- safetensors and GGUF, pure Go vs the reference readers (updated 2026-08-17)

Loading weights is upstream of every inference and training run, and GoAI's safetensors
reader is hostile-gated -- it rejects a header that over-claims the file size before
allocating (V15/V29/B99). The original T885 measurement exposed what that safety and the former
synthetic partial-decode path cost versus the Rust-cored
`safetensors` Python package on a byte-identical 64 MiB fixture (16 f32 tensors of
[1024,1024], deterministic values the Go side bit-checks -- the fairness anchor). Both read
the same file from warm page cache. Current results use ten fresh-process pairs, reverse order on
every pair, and take the median of each best-of-7 inner sample.

| safetensors load, 64 MiB | GoAI (pure Go) | safetensors 0.8.0 (Rust+mmap) | result |
|---|---|---|---|
| Full (all 16 tensors) | 5.670 ms | 5.675 ms | parity (1.001x) |
| One 4 MiB tensor from the file | **0.2825 ms** | 0.4195 ms | **GoAI 1.48x faster** |

`LoadTensor` now validates the chosen entry once and reads common little-endian dtypes directly
into final independently owned storage. The superseded implementation read into a selected-range
buffer, marshaled a synthetic JSON header, copied both into an in-memory container, parsed it, and
copied the payload again. The internal ten-pair A/B improves 614,468 to 280,561 ns/op (**2.19x**),
reduces 12,602,318 to 4,200,899 B/op (-66.67%), and removes 44 allocations. Every widening dtype
uses the same centralized decoder as full loading. A transient whole-file mmap was also built, but
at 347,943 versus 265,247 ns it was 31.18% slower than direct `ReadAt`, so it was removed rather
than promoted by analogy with the successful full-file GGUF optimization.

The structural property both share: extracting one tensor touches only that tensor's bytes,
not the whole file. GoAI's one-tensor load (0.2825 ms) is ~20.1x faster than its own full load
(5.670 ms) of the 16-tensor file -- the O(one tensor) path T903/T904 built, now without synthetic
framing. Run: `ST_BENCH_FILE=/tmp/st.safetensors .venv/bin/python
testdata/bench_safetensors_load.py` then `ST_BENCH_FILE=/tmp/st.safetensors go test
./format/safetensors -run LoadCompare -v`; use `-run '^$' -bench BenchmarkLoadTensorFile -benchmem`
for the committed allocation benchmark. Raw samples are under
`internal/benchcompare/leadership/evidence/m2-safetensors-loadtensor-direct-20260817`.

**GGUF -- closed by the bulk-copy and mmap sequence.** This historical measurement first exposed
the scalar F32 decode loop; T907 replaced it with a bulk copy. The remaining whole-file buffered
staging copy was removed on 2026-08-17 by the mmap path documented below. The current matched
result is GoAI **2.05x ahead** of gguf-py 0.19.0, so the former 5.4x deficit is no longer current.

### Vision models forward + train vs PyTorch (T884, 2026-07-20)

The torch comparison covered LLM ops and the GPT training step (T883); T884 extends it to
computer vision -- a ViT and a small CNN classifier, forward-only and a full training step
(forward + cross-entropy + backward, no optimizer), at 32x32x3, batch 8, f32. The fairness
anchor is identical geometry: both the GoAI and torch models carry exactly 807,306 (ViT) and
1,562 (CNN) parameters, verified on both sides at runtime. GoAI: internal/benchcompare
BenchmarkViT*/CNN* (GOEXPERIMENT=simd cpu, Metal via cgo, Vulkan via MoltenVK); torch 2.12.1,
testdata/bench_vision_torch.py (median-of-12, warm-up excluded, MPS synchronized). Run
`make bench-vision-python` alongside the tagged Go benchmark.

| img/s | GoAI cpu | GoAI Metal | GoAI Vulkan | torch-cpu | torch-mps |
|---|---|---|---|---|---|
| ViT forward | 775 | 111 | 97 | 2034 | 4352 |
| ViT train | 155 | 39 | 35 | 652 | 1592 |
| CNN forward | 8701 | 7375 | 6264 | 25744 | 17832 |
| CNN train | 2618 | 1083 | 1048 | 9453 | 6017 |

torch is ahead everywhere, but the two models fail for different reasons, and the ViT gap is a
GoAI inefficiency rather than a ceiling:

- **ViT (~40x behind torch-mps) -- a fixable batching defect.** vision/vit.go's ViT.Forward
  loops over the batch internally: `for b := range rows { slice image b; forwardOne }` then
  concat, so a batch of 8 runs as 8 independent length-65 encoder forward+backward passes. On
  the GPU every one of the hundreds of per-image ops pays the ~0.27 ms Metal command-buffer
  dispatch floor, x8 -- catastrophic. torch batches [8,65,128] into one attention. On CPU (no
  dispatch floor) the same defect is only 2.6-4.2x. The GPT/MHA path already batches
  attention; porting that to the ViT encoder is booked as T908 and is the single biggest
  vision lever.
- **CNN (2.4x fwd / 5.6x train on the GPU) -- an ordinary fusion gap.** The CNN is natively
  batched on both sides, so this is the fused-conv + fused-autograd-backward story from the
  training-step section: torch fuses, GoAI runs separate conv/pool/backward ops.

An honest inversion worth noting: for these toy shapes GoAI's CPU beats its own Metal and
Vulkan on every row -- 32x32 batch-8 is small enough that GPU dispatch overhead dominates
useful compute. GoAI's GPU backends pay off at larger shapes (the LLM sections), not here.
Measuring the incumbent again surfaced a concrete GoAI optimization (T908), the vision analog
of the GGUF per-element finding (T907).

### Metal CNN graphs with changing batch sizes

`CNN.Forward` and `CNN.LossAndGrad` use the Metal graph for eligible inputs.
The [current CNN comparison](../BENCHMARKS.md#cnn-graph-on-m2-pro) measures the
fixed-size case. For changing batch sizes, Metal retains four graph shapes
each for inference and training. The training graph applies ReLU after max
pooling to compute the same activation on the smaller tensor.

An M2 Pro running Go 1.27.4 with SIMD measured the two-stage F32 CNN with
32×32 RGB inputs. The host received logits for inference and the loss and all
parameter gradients for training. Each entry is the median of six alternating
campaign medians after warming all shapes.

| Batch sizes | One cached shape, forward | Four cached shapes, forward | One cached shape, loss and gradients | Four cached shapes, loss and gradients |
|---|---:|---:|---:|---:|
| 8 and 2 | 6.322 ms | 0.395 ms | 15.175 ms | 0.863 ms |
| 8, 2, 4, and 1 | 6.109 ms | 0.386 ms | 15.101 ms | 0.623 ms |
| 8, 2, 4, 1, and 3 | 6.106 ms | 6.134 ms | 15.069 ms | 14.947 ms |

### Sampler top-k via quickselect (§T626, 2026-07-14)

`Sampler.Dist` is the other end of every generated token: it turns a logit vector
into a probability distribution, applying whatever truncation the sampler is
configured for. Each truncation path (top-k, top-p, locally-typical) sorted the
**entire** vocabulary with `sort.Slice` just to keep a handful of tokens. Measured
floor at V=50257 (the plain softmax is the baseline):

| path | ns/op | over softmax |
|---|---|---|
| plain softmax | 441 µs | — |
| top-k=40 | 5637 µs | +5.2 ms (full sort) |
| top-p=0.9 | 5856 µs | +5.4 ms |
| typical | 6970 µs | +6.5 ms |

Top-k only needs the k largest, not a total order, so it now uses **quickselect**
(`kthLargest`, deterministic median-of-three pivot, O(V) average) to find the k-th
largest logit and mask everything below it. Same-session A/B (`BenchmarkDistTopK40`
vs `…Naive`, interleaved):

| top-k=40 | ns/op | allocs/op |
|---|---|---|
| full sort (old) | 5637 µs | 5 |
| quickselect (new) | 562 µs | 3 |
| factor | **10.0×** | — |

Output is bit-identical (`TestDistQuickselectParity` compares against the old
full-sort across 9 sampler configs × {64, 1024, 50257} vocab × 3 seeds ≤ 1e-12;
`TestKthLargest` checks the selector against a full sort on adversarial inputs). The
top-p and typical paths were switched to a typed `slices.SortFunc` (no reflection),
but that alone measured only ≈1.06× — modern `sort.Slice`'s reflection overhead is
small and the O(V log V) sort work dominates.

### Sampler top-p via bounded nucleus selection (§T627, 2026-07-14)

The real top-p win is algorithmic. The nucleus is almost always a tiny fraction of
the vocabulary, so `nucleusTopP` quickselects the top-512 candidates (far more than
any realistic nucleus), sorts only those, and accumulates in exact descending order
until the mass crosses `p` — falling back to a full sort only when the nucleus
genuinely exceeds the candidate set. Because the accumulation order is unchanged the
result is bit-identical, and the fallback means it is never worse than the old sort.

| top-p | logits | ns/op (old → new) | factor |
|---|---|---|---|
| p=0.9 | peaky (realistic, small nucleus) | 3651 µs → 596 µs | **6.1×** |
| p=0.99 | flat (nucleus > candidates → fallback) | 5980 µs → 5512 µs | 1.08× (no regression) |

Real LLM logits concentrate their mass on a handful of tokens, so the peaky row is
the case that matters in practice. The flat row confirms §C3 — even when the bounded
probe misses and the code re-sorts, the typed fallback beats the old reflection sort.
Parity is locked by `TestDistQuickselectParity` (top-p configs, ≤ 1e-12 vs the old
full sort over {64, 1024, 50257} × 3 seeds).

Locally-typical sampling (§T628) gets the same bounded selection, with two wrinkles:
it orders by the typical score `|−log p − H|` (ascending) while accumulating
*probability*, and it keeps the exact index prefix rather than a value threshold —
`|score|` can tie across two distinct probabilities symmetric about `e^−H`, so a
threshold would be ambiguous. The win is smaller because the per-token entropy and
score computation (two logs over the whole vocab) is unavoidable O(V) and dominates
once the sort is removed:

| sampler | logits | ns/op (old → new) | factor |
|---|---|---|---|
| typical τ=0.9 | peaky | 4603 µs → 1618 µs | **2.85×** |
| typical τ=0.95 | flat (fallback) | 6883 µs → 6585 µs | 1.05× (no regression) |

Together the three truncation paths — top-k (§T626, 10×), top-p (§T627, 6.1×) and
typical (§T628, 2.85×) — take `Sampler.Dist` off its per-token full-sort of the
vocabulary, bit-identically.

### The combined-config trap: quadratic nucleus selection (§T629, §B58)

Measuring the *full* host cost per token (`SampleWithHistoryRealistic`: temp +
top-k=200 + top-p=0.9 + repeat penalty, V=50257) surfaced a surprise — **7.5 ms**,
worse than the plain softmax. The cause was in the nucleus quickselects: their
two-way partition degrades to O(n²) when most keys are equal, and a top-k that
already masked all but 200 tokens to zero left ~50k identical zeros for the top-p
quickselect to partition one at a time. The per-truncation benchmarks never showed
it (each path alone sees distinct keys), and parity was always correct — only the
combined config exposed it.

A three-way (Dutch-flag) partition resolves the equal-key band in a single pass:

| combined sampler (top-k + top-p + penalty) | ns/op |
|---|---|
| two-way partition | 7527 µs |
| three-way partition | 611 µs (**12.3×**) |

Lesson: a selection helper fed post-truncation data has *many* duplicate keys — make
it duplicate-robust, and benchmark the **combined** sampler config, not each
truncation in isolation. The 0.61 ms host cost this leaves is what makes the
SIMD+GPU overlap analysis in ADR-0021 valid (≈13% of a ~4 ms GPU decode step); the
7.5 ms figure would have inverted that conclusion.

### The CGO0-default fallback devirtualization (§T645/§T646, 2026-07-15)

The `cpu` backend registers only ~12 optimized kernels (matmul, conv2d, pools, MHA,
softmax, retention, add-bias forward); every other op falls back to the `ref`
backend (the §V9 numerical-truth reference), which is written per-element
(`AtF64`/`SetF64` dispatch). A `GOAI_LOG_FALLBACK=1` audit (§T401 method) on a real
CPU Mamba/MoE/MLA char-LM training exposed how much of the CGO0-default training path
this covers — fallbacks per training run, by call count:

| op | calls/run | was |
|---|---|---|
| `addbias_backward` | 6250 | per-element ref |
| `silu_backward` | 2500 | per-element ref |
| `crossentropy` + `_backward` | 1500 | per-element ref |
| `conv1d`, `softplus` (fwd) | 805 each | per-element ref |
| `ssm`, `mla`, `moe*`, `wkv` | 250–805 | per-element ref |

Every one of these was devirtualized in `backend/ref` (typed dtype-switched fast
paths + generic fallback, bit-identical, each with a new F32 forward/backward parity
test since the suites were F64-only). The per-op speedups match the sibling
devirtualizations (≈7–15× on the typed kernel). Note the audit's fallback *counts*
are unchanged afterward — and that is correct: devirtualizing `ref` does not remove
the `cpu→ref` fallback (cpu still has no kernel for these ops), it makes the `ref`
path fast. The fallback dispatch itself (a map miss + one indirection) is negligible
next to the now-typed kernel, so a fast `ref` fallback is the complete fix, not a
reason to duplicate every op into `cpu`.

Two method lessons: (1) a crude "grep the op name in the cpu package" audit is
unreliable — registration patterns vary; `GOAI_LOG_FALLBACK` on the real workload is
the definitive gap-finder. (2) Re-running that audit measures *coverage* (which ops
route to ref), not speed — the speed win is per-op-typed, so verify it with the op's
own parity/gradcheck, not a fallback-count diff.

### Direct reference elementwise loops (T-01KYJREH8QF2H, 2026-08-25)

The typed reference elementwise paths previously retained two lower-level
costs: `Numel` supplied the loop bound without proving the lengths of the raw
storage slices, and a function value computed each element. The kernels now
establish slice bounds once and dispatch a zero-size functor once before direct
operation-specific loops. M2 disassembly confirms direct `fadd`, `fsub`,
`fmul`, and `fdiv` loop arms with no indirect branch or `FMADD`.

Nine fresh-process Apple M2 Pro pairs alternate baseline/candidate order and
run 1,000 operations per benchmark with `GOMAXPROCS=1`:

| reference operation | baseline | direct loop | result | paired wins |
|---|---:|---:|---:|---:|
| Add F64 4K | 20,192 ns | 7,762 ns | **2.6014x** | 9/9 |
| Add F32 4K | 14,038 ns | 6,604 ns | **2.1257x** | 8/9 |
| ReLU F64 64K | 1,050,402 ns | 731,328 ns | **1.4363x** | 7/9 |
| Tanh F64 64K | 1,596,969 ns | 1,628,712 ns | neutral, 0.9805x | 4/9 |

Bytes and four allocations per call are unchanged. Tanh bounds the claim:
removing dispatch is immaterial when the direct libm call dominates. Frozen
pre-change scalar loops remain bit-exact for all registered F64 and F32
operations, including NaNs, infinities, signed zero, and F32
widen/compute/narrow semantics.

Raw staged and final samples, executable hashes, compiler diagnostics, and
reproduction commands are in
[`m2-ref-elementwise-devirt-20260825`](../internal/benchcompare/leadership/evidence/m2-ref-elementwise-devirt-20260825/README.md).
The generalized detector proposals are
[perfscan issue #904](https://github.com/jxsl13/perfscan/issues/904) and
[perfscan issue #905](https://github.com/jxsl13/perfscan/issues/905).

### Bit-identical reference MLA RoPE score interchange (T-01KYMDP9EMFTB, 2026-08-24)

The reference MLA score previously completed one scalar RoPE dot per key. The
new path transposes the shared RoPE keys once, keeps the reduction dimension
ascending, and updates independent key scores in the inner loop. Every score
therefore observes the same floating-point operation order; this is an exact
output-axis interchange, not multi-accumulator reassociation.

Seven process-order-alternated Apple M2 Pro pairs run ten complete F64 reference
MLA calls per fresh `GOMAXPROCS=1` process at seq=512, heads=8, content width=64,
RoPE width=32, causal:

| reference `OpMLA` | baseline | interchanged | result |
|---|---:|---:|---:|
| median time | 245.062725 ms | 222.883521 ms | **1.0995x faster** |
| paired wins | 2/7 | 5/7 | candidate |
| median bytes/op | 3,282,433 | 3,413,504 | +131,071 B/op |
| median allocations/op | 15 | 14 | one removed |

A frozen-loop tolerance-zero test detects reversed reduction order, and CPU/ref
MLA remains bit-identical for F32/F64, three geometries, and both causal modes.
The trade is explicit: the transposed key view costs 128 KiB at this shape, while
one combined RoPE backing buffer removes an allocation. This claim covers only
explicit reference `OpMLA`; the optimized CPU backend and model-level path are
unchanged.

The same assessment found that current KDA already has no PS4008 site: its hot
state row uses AXpy-style updates and existing `dot4`, so no KDA source changed.
Raw samples, executable hashes, profile attribution, and claim boundaries are in
[`m2-ps4008-kda-mla-20260824`](../internal/benchcompare/leadership/evidence/m2-ps4008-kda-mla-20260824/README.md).
The generalized exact-interchange opportunity is
[perfscan issue #902](https://github.com/jxsl13/perfscan/issues/902).

### Head-to-head: llama.cpp on the SAME weights (§T607)

The decode benchmark's llama (17.7 M parameters, dim 512, 6 layers, GQA 8/2,
F32) is exported as a llama.cpp-loadable GGUF by
`go run ./internal/benchcompare/exportgguf`, so both engines time **identical
weights** (llama-bench b9960, 3 repetitions, same machine):

| Engine | prefill (pp64) | decode (tg64) |
|---|---|---|
| llama.cpp Metal | 15,900 ± 751 tok/s | 1,098 ± 72 tok/s |
| llama.cpp CPU (Accelerate BLAS) | 8,778 ± 355 tok/s | 1,143 ± 35 tok/s |
| GoAI metal (batched decoder) | 11,068 tok/s | 263 tok/s |
| GoAI vulkan (batched decoder) | — | 245 tok/s |

Read: our batched prefill is within 1.4× of llama.cpp's Metal prefill — the
one-command-buffer recording strategy holds up. Single-token decode is ≈4.2×
behind: llama.cpp's hand-tuned kernels and years of decode-path engineering
(and at this toy size, Apple's Accelerate BLAS alone already saturates it).
Honest caveat: 17.7 M parameters is far below production size; the gap
composition will differ at 7B-class sizes where memory bandwidth dominates.

**Independent M2 reproduction (2026-07-20).** The head-to-head was re-run live on
this Apple M2 Pro to validate the harness end to end — `exportgguf` writes the
GGUF, `llama-bench b-current` and the batched-decoder benchmark race the same
weights in one session:

| Engine | prefill (pp64) | decode (tg64) |
|---|---|---|
| llama.cpp Metal | 17,397 ± 11,973 t/s | 723 ± 36 t/s |
| GoAI metal (batched) | 8,613 t/s | 236 t/s |

The decode gap reproduced at ≈3.1× (better than the 4.2× above, because
llama.cpp's tg64 landed lower this run — 723 vs 1,098). The pp64 gap looks worse
(≈2×) but llama.cpp's prefill error bar spans ±11,973 t/s at this toy size, so the
point estimate is not separable from noise; only decode is a stable comparison
here. Both readings confirm the recorded figures are the right order and the gap
is real, not a harness artifact. The production-scale story is the three-way
TinyLlama-1.1B head-to-head below, where the toy-size caveat is discharged.

**Historical Apple production-scale head-to-head (T887, 2026-07-20).** This
section preserves the original campaign as history; its 9.9 tok/s GoAI decode,
82 tok/s prefill, and 20-23x conclusion are superseded by the matched
2026-08-17 current-main attribution below. A real TinyLlama-1.1B Q4_K_M GGUF (669 MB, downloaded to
models/) timed by both engines on the same M2 Pro Metal GPU, same file: llama.cpp llama-bench
b9960 (3 reps) vs GoAI's batched quant decoder (gguf.ReadRaw -> nlp.QuantLlamaFromGGUF ->
gpu.NewQuantMetal, best-of-3; harness internal/benchcompare/prod_decode_external_test.go gated
on TINYLLAMA_GGUF).

Three Apple-Metal engines on TinyLlama-1.1B at ~4-bit -- GoAI and llama.cpp share the Q4_K_M
GGUF; MLX (Apple's own framework) runs a native 4-bit quant of the same base model, converted
with `mlx_lm.convert -q --q-bits 4` (companion testdata/bench_mlx.py):

| engine (TinyLlama-1.1B ~4-bit, M2 Metal) | prefill | decode (tg64) |
|---|---|---|
| MLX (Apple, native 4-bit) | 953 t/s (pp56) | 230.6 t/s |
| llama.cpp Metal (Q4_K_M) | 1754 t/s (pp64) | 197.2 t/s |
| GoAI Metal (Q4_K_M, batched quant) | 82 t/s (pp64) | 9.9 t/s |

The hoped-for narrowing at scale does not happen -- the decode gap goes from ~3x at 17.7 M to
~20-23x at 1.1 B, and it is NOT llama.cpp-specific: Apple's own MLX decodes even faster than
llama.cpp (231 vs 197 t/s), so GoAI trails BOTH mature Apple-Metal engines ~20x. That pins the
cause on GoAI's kernel maturity, not one incumbent's tricks: (1) GoAI's Q4_K dequant kernels are
one-thread-per-output, not MPS-class (T416), so the quant path that buys 4x memory costs
throughput and at 1.1 B the dequant dominates every decode step; (2) both llama.cpp's hand-tuned
Metal Q4_K kernels and MLX's fused Metal graph are years of decode-path engineering GoAI has not
matched at this size. It is a uniform kernel-efficiency gap, not a broken path: GoAI's
prefill/decode ratio (8.3x) matches llama.cpp's (8.9x), it loads the model at the correct config
(vocab 32000, dim 2048, 22 layers, GQA 32:4) and its quantized decode is f32-exact against
gguf-py, so the comparison is same-base-model, ~4-bit, same-machine. The lever is
production-grade Q4_K Metal kernels + attention fusion -- the core competency of both incumbents,
a large kernel effort. Re-run: GoAI `TINYLLAMA_GGUF=$PWD/models/tinyllama-1.1b-q4km.gguf
GOEXPERIMENT=simd VK_ICD_FILENAMES=$VK_MOLTENVK_ICD go test -tags vulkan ./internal/benchcompare
-run TestProdDecodeGGUF -v`; llama.cpp `llama-bench -m models/tinyllama-1.1b-q4km.gguf -p 64 -n 64
-r 3`; MLX `.venv/bin/python testdata/bench_mlx.py` (after the one-time convert). MLX quant scheme
differs from Q4_K (its own affine 4-bit), so weights are not byte-identical -- a
precision-matched engine comparison, not a same-weights one.

Honest read of the gaps (as of 2026-07-14):

- **CPU vs vendor BLAS** (BLAS = the decades-old optimized linear-algebra
  libraries behind numpy/torch): our pure-Go f64-accumulating GEMM (general
  matrix multiply) reaches ≈68 GFLOP/s where torch-cpu reaches ≈2700 — that
  class of gap needs f32 SIMD kernels (SIMD = single-instruction-multiple-data,
  the CPU's vector math unit) and is tracked as the §T11b track; the same
  applies to attention (torch's fused SDPA at 0.7 ms vs our 20.6 ms).
- **Metal matmul at 1.4 TFLOP/s vs torch-mps 4.2** reflects Apple's MPS-tuned
  kernels; measured history in §T434.
- **The 2026-07-14 CPU arc** (norms, softmax, attention, conv output path)
  multiplied the end-to-end CPU transformer to 6.4× forward / 6.1× training of
  its previous-day numbers — the per-op rows above are AFTER that arc.
- FlashAttn and Retention received their typed parallel CPU kernels on
  2026-07-14 (29.6×/8.4×/12.7×, §T610) — no `ref ≡ cpu` row remains.

## Baselines (Pure-Go reference, §T5–§T9)

Reference kernels favor clarity over speed (index math via `Unravel` allocates
per element) — the high alloc counts are exactly what §T11 removes. Recorded so
the optimized kernels have a concrete target:

| Benchmark | ref ns/op | cpu ns/op | speedup | note |
|-----------|-----------|-----------|---------|------|
| AddF64 4K | ≈1.27e5 (4104 allocs) | ≈1.2e4 (9 allocs) | ≈10× | §T11, bit-identical |
| MatMulF64 128³ | ≈9.1e6 (0.46 GFLOP/s) | ≈2.97e5 (14.1 GFLOP/s) | ≈31× | §T12/§T12b, bit-identical |
| MatMulF64 256³ | — | ≈9.22e5 (36.4 GFLOP/s) | +31% vs ikj | §T12b 4-row blocking |
| MatMulF64 512³ | — | ≈5.30e6 (50.6 GFLOP/s) | — | §T12b |

(Indicative darwin/arm64 numbers; treat the committed CI run as the source of
truth. Machine/arch is recorded alongside any comparison. §T12b's 4-row register
blocking preserves per-element k-order → still bit-identical to ref (V11 tol 0).
Next GFLOP/s gains: archsimd FMA microkernel on amd64, §T11b.)

## Cross-language baseline: GoAI vs PyTorch (§R67, 2026-07-06)

The per-kernel tables above compare GoAI against its own Pure-Go reference. This
one compares the optimized `cpu` GEMM against **PyTorch** (the parity target),
head-to-head on identical sizes/dtypes. Harness: `backend/cpu/gflops_bench_test.go`
(Go, `GFLOP/s` metric) + `testdata/bench_torch.py` (torch). Dense N×N = 2·N³ flops.

```sh
go test ./backend/cpu -run '^$' -bench 'GEMM.*gflops' -benchtime=1s
.venv/bin/python testdata/bench_torch.py
```

| dtype · N | GoAI cpu | PyTorch (Accelerate) | GoAI / torch |
|-----------|---------:|---------------------:|-------------:|
| f64 512   | 60.6  | 660.3  | 9.2% |
| f64 1024  | 69.3  | 683.6  | 10.1% |
| f32 512   | 58.5  | 2312.8 | 2.5% |
| f32 1024  | 70.4  | 2734.7 | 2.6% |

(Indicative darwin/arm64, Apple M2 Pro, torch 2.12.1, Go 1.26. Committed CI is the
source of truth.) Two levers, in priority order (see
`docs/research/02-frontier-and-perf-2026-07-06.md` for the full roadmap):

1. **f32 SIMD width** — GoAI f32 ≈ f64 (≈70 GFLOP/s), but torch f32 is ≈4× its f64.
   Our kernel does not exploit f32's 2× lanes; a SIMD microkernel roughly doubles
   f32 throughput (portable, no AMX needed).
2. **BLIS/Goto blocking + asm microkernel** — packing + register blocking lifts a
   scalar kernel to ≈50-60% of scalar peak; asm/`avo`/Go-1.26-`simd` closes most of
   the rest. The residual (Apple AMX / AVX-512) is a documented cgo-gate candidate,
   not a pure-Go target.

## The first cgo gate: Metal/MPS (§T20, PASSED 2026-07-05)

All three §C2 conditions held before merge: (1) Pure-Go GEMM at its documented
ceiling (§T12/§T12b); (2) benchmark over the §C3 threshold (≥1.5×); (3)
`CGO_ENABLED=0` default build untouched (`-tags metal` isolation).

| f32 GEMM | cpu (Pure-Go ceiling) | metal (MPS) | speedup |
|----------|----------------------|-------------|---------|
| 512³  | 4.50ms · 59.7 GFLOP/s | 0.99ms · **272 GFLOP/s** | **4.6×** |
| 1024³ | 30.2ms · 71.1 GFLOP/s | 2.37ms · **906 GFLOP/s** | **12.7×** |

Cross-tolerance (§V11): rtol(K) = 1e-6·√K (MPS accumulates in f32 and reorders).
Run: `make metal-test` / `make metal-bench` (darwin + cgo only).

## Cross-backend coverage: `make bench-compare` (§T92, extended §T338)

`internal/benchcompare` times each accelerated op on ref/cpu/metal/vulkan side by
side. Rows (2026-07-12): MatMul (256/512/1024), MHAForward/MHABackward, FlashAttn,
Retention/RetentionBackward, Softmax, RMSNorm, Conv2D (n8c16hw32 latency probe +
n8c64hw56 ResNet-block, §T341). Snapshot after the
§T335–§T337 GPU-overhead work (M2 Pro, medians, 30x):

| Op (shape) | ref | cpu | metal | vulkan |
|------------|----:|----:|------:|-------:|
| FlashAttn (512·8·64, causal) | 761ms | 757ms | 12.1ms | 12.2ms |
| Retention (512×64, γ .968)   | 87.7ms | 87.7ms | 10.6ms | 10.8ms |
| RetentionBackward (512×64)   | 319ms | 319ms | 20.2ms | 20.4ms |
| Softmax (2048×2048)          | 83.0ms | 82.8ms | 1.65ms | 1.71ms |
| RMSNorm (2048×2048)          | 78.8ms | 80.7ms | 1.80ms | 1.72ms |
| LayerNorm (2048×2048)        | ≈80ms  | ≈80ms  | 1.66ms | 1.70ms |

Regression check 2026-07-13 (§T524, after the T504–T523 era incl. the cpu worker
pool): every row re-measured within noise or slightly better (FlashAttn metal
12.1→10.8ms, RMSNorm metal 1.80→1.63ms; MatMul 1024 metal 1645 GFLOP/s, vulkan
582 vs 594 GFLOP/s recorded at §T335). No drift to investigate.

§T528 (2026-07-13): vulkan MHABackward got the metal-style matmul decomposition
(strided matmuls + packed softmax + jacobian, 7 staged submits): 71.5ms → 4.74ms
(15.1×), now 1.5× behind metal's MPS path. The per-op vulkan MHA FORWARD stays on
flash DELIBERATELY: §T398 measured the decomposed forward at 6× in isolation but a
real-GPT LOSS (3191→2957 tok/s — vulkan's forward is FFN-bound, not attention-bound);
the backward is different because it was 24× off, far above dispatch overhead.
§T530 real-workload confirmation: full training step (D512 S256 L6, the metal bench
shape, new `BenchmarkGPTTrainingStepVK`): 934.7 → 1591 tok/s = **1.70× vulkan GPT
training** from the backward chain alone (A/B/A file-toggle, medians of 3, a one-off
thermal outlier ruled out with 6 further chain runs).
§T531 profile-driven follow-up: GOAI_TIME_OPS put the FORWARD mha at 19% of the
training step — the §T398 rejection had measured a costlier per-head-submit chain.
Rebuilt in the §T528 structure and A/B/A'd: flash 1590 → chain 1878 tok/s (+18%),
now the DEFAULT for the sq==sk no-window shape (flash keeps window + error fallback).
Cumulative §T528+§T531: **934.7 → 1882 tok/s = 2.01× vulkan GPT training** —
metal-class (its §T399 rework gave 2.04×). Remaining profile: matmul 51% (GEMM
ceiling), attention now ≈14%.
§T534/§B49: profiling METAL's step found the residual adds at 14.6% — the per-op
GPU binary kernels violated ADR-0008 on host-resident tensors. Binary ops now route
to the optimized cpu backend on BOTH GPU backends (with the recorder STRIPPED on the
re-dispatch — §B49: keeping it doubled every routed op's gradients). Final honest
numbers: metal 2985→3219 tok/s (+7.8%), vulkan 1882→1992 (+5.8%, arc cumulative
935→1992 = 2.13×).

History of the row-parallel norm/softmax kernels (all measured 2048×2048, medians):
- Original one-thread-per-row, ≈1024-wide threadgroups → metal 10ms / vulkan 2.8ms.
- §T339 capped metal at 64 threads/threadgroup (dispatch-granularity fix) → ≈3ms.
- §T345/§T346 made them COOPERATIVE — one 256-thread threadgroup per row, coalesced
  strided access + a threadgroup tree reduction (the old kernel's neighbouring threads
  read addresses `dim` floats apart, fully uncoalesced, hitting ≈10% of bandwidth) →
  ≈1.7ms, metal and vulkan at parity — the coalesced kernel is the real, measured win.
- The remaining ≈1.7ms floor was *assumed* to be the host↔device memcpy, but §T348/§B42
  **measured** it: a same-session A/B with `bytesNoCopy` zero-copy vs the copy path showed
  **no difference** (≈1.73 vs ≈1.75ms). The copy is NOT the bottleneck. The kernels move
  ≈48MB at only ≈25 GB/s (≪ the ≈200 GB/s the hardware allows), so the floor is per-op GPU
  dispatch / `waitUntilCompleted` latency + reduction-barrier serialization. The next lever
  for this family is **fewer per-op GPU round-trips** (batch ops into one command buffer with
  barriers, as §T343 did for conv; or a persistent encoder / graph submission) — not
  zero-copy, which was built, measured, and reverted (ADR-0018).

## Real-workload throughput: end-to-end GPT (§T350–§T355)

The per-op tables above are micro-benchmarks; §C3/§B10 require judging optimizations
against a real model. `BenchmarkGPTForward` / `BenchmarkGPTTrainingStep` time a full
transformer forward (and forward+backward) on a realistically-sized synthetic GPT
(vocab 4096, 512-dim, 8 heads, 6 layers, 256 tokens) across every backend. In
`internal/benchcompare` (cpu/metal/vulkan via `make bench-compare`) and, for cpu-vs-metal,
in `backend/metal/gpt_test.go`.

Snapshot (M2 Pro, 2026-07-12, tokens/s, higher is better):

| Workload | cpu (Pure-Go) | metal | vulkan |
|----------|--------------:|------:|-------:|
| GPT forward       | 181 | 4168 | 3647 |
| GPT training step | 41  | 535  | 497  |

Both GPU backends win ≈20× (forward) / ≈13× (training) over the Pure-Go cpu backend.

### The f32-native CPU SIMD campaign, end-to-end (§T656–§T663, 2026-07-15)

The per-op tables record each rung of the "be better than pytorch" CPU grind — the NEON GEMM
(§T656), MHA/Conv routing (§T657), Apple AMX (§T658, ADR-0027), the NEON `exp` for the MHA
softmax (§T660) and the standalone `OpSoftmax` (§T661), the `cblas_sgemv` m=2 decode path
(§T662), and the NEON `erf`-GELU (§T663). Measured **end-to-end on the real f32 GPT forward**
(`BenchmarkGPTForward/cpu`, same vocab-4096/512-dim/8-head/6-layer/256-token model, f32 weights,
M2 Pro), the whole campaign compounds:

| CPU f32 GPT forward | tok/s | ms/forward |
|---------------------|------:|-----------:|
| f32 scalar (no `GOEXPERIMENT=simd`) | ≈1250 | ≈205 |
| + AMX GEMM + vexp MHA/softmax (§T656–T661) | ≈11050 | ≈23.1 |
| + NEON erf-GELU (§T663) | **≈13600** | **≈18.9** |

The **training step** (forward+backward) got its own profile-driven rung (§T664): `gelu_backward`
(18.9% of the step) and `crossentropy` fwd+bwd (10.7%) were **silent reference-backend fallbacks**
(serial scalar `math.Erf`/`math.Exp`) — NEON cpu kernels reusing the same vexp/vgelu leaves made
them 45× / 25× / 32× in isolation, and the whole training step **1.48×** (1325 → 1930 tok/s,
193 → 130 ms). After it, an op-profile shows matmul at 81% — the training step is now
matmul-bound at the AMX ceiling, the same floor the forward reached.

| CPU f32 GPT training step | tok/s | ms/step |
|---------------------------|------:|--------:|
| before §T664 (gelu_bwd + CE on ref) | ≈1325 | ≈193 |
| + NEON gelu_backward + crossentropy (§T664) | **≈1930** | **≈130** |

**≈10.9×** on the whole forward — the per-op wins (AMX matmul, vexp attention/softmax, vexp
GELU) stack into an order-of-magnitude real-workload speedup. A profile-driven progression: once
the AMX/vexp rungs landed, a `GOAI_TIME_OPS` op-profile showed matmul at 54% (Apple's AMX
ceiling), then GELU at 13.6% as the next non-ceiling elementwise cost (scalar `math.Erf`) — its
vectorization (§T663) alone bought the last 1.21×. This confirms the f32-native fast paths are on
the inference critical path (f32 models route matmul→AMX, MHA/softmax/GELU→NEON), not dormant —
f64 is only the gradcheck/reference regime. The fast path is opt-in, so `make bench-compare` must
run with `GOEXPERIMENT=simd` to see it; the default build stays bit-exact.

**BUT autoregressive DECODE is the opposite (§T360).** `BenchmarkGPTDecode` times one-token-per-step
generation with a KV cache — the real inference workload. Each step's ops are tiny (seq=1), so the
per-op GPU dispatch / `waitUntilCompleted` round-trip (≈200 µs, and a decode step is ≈95 ops)
dominates, and the CPU — which runs the tiny compute with no round-trip — **wins**:

| Workload | cpu | metal |
|----------|----:|------:|
| GPT decode (tok/s, higher better) | ≈101 | ≈44 |

So Metal is ≈2.3× **slower** than cpu for decode *on the per-op path*. The systemic fix — batch a
whole decode step into one command buffer (one submit + one wait instead of ≈95) — is **done**:
the recorder / `nlp/gpu` program below (ADR-0019, §T404–§T432).

But this is **size-dependent** (§T361): as the model grows, the per-op GPU *compute* eventually
outweighs the fixed dispatch overhead and the GPU wins decode too. Measured decode, metal/cpu ratio
(lower = GPU faster):

| model | metal / cpu decode |
|-------|-------------------:|
| dim 512, 6 layers    | 2.7× (cpu wins) |
| dim 1024, 12 layers  | 0.99× (a wash)  |
| dim 2048, 24 layers  | 0.62× (GPU wins) |

So a blanket "decode on cpu" would be *wrong* for large models. `GPT.Generate` / `Llama.Generate`
run decode on `backend.Default()` but accept `nlp.WithBackend(be)` so the caller — who knows the
model size and hardware — can put small-model decode on the CPU. For serious GPU decode
throughput, use the batched decoders below instead of the per-op path.
Getting here was measurement-driven: the forward jumped 3.3× (1264→4168) once §T352 found
that **GELU and bias-add were silently falling back to the CPU reference** — they, not the
norm/attention kernels earlier fires had tuned, were ≈half the forward. The training step
rose as §T353/§T354 moved the GELU and bias-add **backwards** onto the GPU too. The lesson
(§V22): profile the real workload to find the bottleneck before optimizing a kernel. The
next measured training bottleneck is the MHA backward (≈21 ms/layer, a naive
one-thread-per-query atomic kernel).

## Batched GPU decode: the recorder & `nlp/gpu` (ADR-0019, §T404–§T432)

The per-op decode problem above (≈95 dispatch round-trips per token) is solved by the
**recorder**: record every op of a decode step into ONE command buffer over device-resident
weights and KV cache, then submit + wait once. The public constructors in
`nlp/gpu` select a registered driver. `gpu.NewMetal` and `gpu.NewVulkan`
pin the backend in these comparisons. The returned decoder exposes `Step`,
`StepN` and `Generate`. The corresponding benchmarks live in
`internal/benchcompare/decode_bench_test.go` and build with `-tags vulkan`
on macOS with cgo (§T425/§T430).

| Benchmark (M2 Pro, 2026-07-12, tok/s) | metal | vulkan | per-op metal |
|---------------------------------------|------:|-------:|-------------:|
| `BenchmarkLlamaDecode` (1 token)                | 205  | 200  | 7.5 (**27× slower**) |
| `BenchmarkLlamaPrefill` (64-token prompt, StepN) | 5054 | —    | 140 sequential (**36×**) |
| `BenchmarkLlamaDecodeLongContext` (@pos 1920)    | 72.3 | 71.0 | — |

Long context needed its own lever (§T428–§T432): the original two-pass MHA kernel is serial in
sequence length, a cliff at large KV (242 ms/step @2k context). A **cooperative kernel** — one
32-lane simdgroup (Metal) / subgroup (Vulkan) per (query row, head), online-softmax partials
merged via lane shuffles — covers every attention surface: recorder decode (§T428/§T429,
242→13.8 ms, 17.6×), recorder prefill windows (§T431, 291→104 ms), and the per-op `OpMHA`
path (§T432, sq=1 @sk=1920: ≈40→2.18 ms). Quantized decode (`NewQuant`, §T413–§T416) trades
≈16% speed for 4× less weight memory (value = memory, not speed — measured, §T416). Its QUALITY
cost, measured on a trained model (§T477): Q8_0 and Q4_0 are both near-lossless there —
teacher-forced CE deltas within noise (+0.001 / −0.013 bits) and 99% / 97% argmax agreement
with f32. Measure agreement TEACHER-FORCED; a free-running comparison diverges at the first
mismatch and then scores different contexts (a metric artifact).

### Speculative decoding on dispatch-bound decoders: drafting must be free (§T434/§T446)

Both measured on the same in-repo-trained char-level base (dim 96, 3 layers, M2 Pro,
2026-07-13; medians of 3, real trained drafts/heads, greedy):

| Scheme | Acceptance | Lossless | tok/s vs plain | Speedup |
|--------|-----------:|:--------:|---------------:|--------:|
| Draft-model speculative (1-layer draft, §T434) | 81% | yes | 1150 → 1293 | 1.12× |
| **Medusa chain (3 linear heads, §T446/§T455)** | 97% | no (typical acceptance) | 1152 → 3546 | **3.08×** |
| **Prompt-lookup, n-gram (§T452)**              | 15% | yes | 1121 → 2020 | **1.80×** |

Round cost is everything on a dispatch-bound decoder. Medusa's first version paid 2 steps per
round (a StepHidden to draft, a StepN to verify) and reached 1.81×; §T455 folded the drafting
into the verify pass — StepNHidden returns the window's hidden rows, so the heads draft the
NEXT window from the CURRENT verification (the §T419 lastTok-lead-window convention) — making
a round ONE step for up to K+1 tokens: 3.08×. Prompt-lookup's round was always one step but
draws its candidates from history matching, so it needs repetitive output (here: the grammar
corpus) — at 15% acceptance it still yields 1.80× because ≈2.2 tokens/step. Medusa works on
any text its heads learned. Draft-model speculative pays a real decoder step per drafted token
and needs compute-bound (large) targets.

Draft QUALITY is a separate lever from round cost (§T472): acceptance measures how well the
draft matches the TARGET's distribution — which is what distillation optimizes directly. On the
same task, same draft architecture, same step budget and same init, a draft trained
independently on the corpus reached 73% acceptance while a draft DISTILLED from the target's
logits (`nn.GKDLoss`, forward KL) reached 88% (`TestDistilledDraftImprovesSpeculative`). If you
need a draft model, distill it from the target.

Same setup, opposite outcomes — the acceptance rate was never the problem. A batched decode
step is dispatch-bound (cost ∝ recorded ops, not compute), so a 1-layer draft model still pays
≈1/3 of a target step per drafted token and k·t_draft+t_verify eats the win. Medusa's heads
draft **host-side for free** (one [dim,vocab] projection each), so a round costs ≈2 steps for
up to K+1 tokens. Lesson pair: on dispatch-bound decoders use free-drafting schemes (Medusa,
prompt-lookup); draft-model speculative needs compute-bound (large) targets where
t_draft/t_target is small. Standing measurements: `TestSpeculativeWithTrainedModels` and
`TestMedusaGenerateGPTTrainedThroughput` in `nlp/gpu` (skipped under `-short`) train their
models in-repo and re-measure on every full suite run.

## Regression policy (§V5)

- An optimized kernel PR includes `benchstat old.txt new.txt`.
- CI fails a benchmark that regresses beyond noise on the reference baseline.
- The cgo gate (§C3): merge a cgo backend only when it beats the **optimized**
  Pure-Go kernel by ≥1.5× or reaches ≥80% of the C++ baseline the Pure-Go path
  cannot — measured on a real workload, not a micro-bench (§B10).

## Real-model-size decode (§T543)

A 124M-parameter GPT-2-small-shaped model (12 layers, d=768, vocab 50257 — synthetic
random weights, converter-mechanics fire; real weights are download-gated) through
`GPT2FromHF` → the batched decoders: **metal 51 tok/s, vulkan 59 tok/s** f32 greedy
decode (batched tokens bit-matching the analysis-path full forward on metal; note
the small-scale ordering INVERTS at d=768 — vulkan's decode kernels lead here). First at-scale figures for the
GPT pipeline.

Quantized decode at the same class (§T545/§T546, 124M-class Llama d=768/12L/GQA
12-4):

| 124M decode (tok/s) | f32 | Q8_0 | Q4_K |
|---------------------|----:|-----:|-----:|
| metal               | 76.0 | 57.3 | 66.4 |
| vulkan              | 61.8 | 70.6 | **72.4** |

Two findings: Q4_K outruns Q8_0 at this width on BOTH backends (less weight
traffic per token), and the backends INVERT on quant-vs-f32 — metal's MPS f32
matmuls are fast enough that dequant costs, vulkan's tiled kernels are
bandwidth-bound so quant WINS (Q4_K is the fastest 124M decode measured on
either backend). Weight memory: f32 ≈500MB → Q8 ≈130MB → Q4_K ≈70MB.
Language-quality numbers need real weights (download-gated).

## KV-cache memory tiers (§R108, §T619)

The key/value cache dominates long-context inference memory. GoAI offers two compressed
tiers beyond raw f32; both are pure-Go and drop into the decode path. Footprint measured at
dim=512 over 100 rows (keys + values), `TestTurboQuantMemoryHierarchy`:

| Cache                      | Bytes   | vs f32 | vs Q8_0 |
|----------------------------|---------|--------|---------|
| f32 (uncompressed)         | 409,600 | 1.0×   | —       |
| Q8_0 8-bit (`QuantKVCache`, §R108) | 108,800 | 3.8×   | 1.0×    |
| TurboQuant 2-bit (`TurboQuantKVCache`, §T619) | 41,600 | 9.8×   | 2.6×    |

Q8_0 is the near-lossless safe tier; TurboQuant is the extreme sub-4-bit tier
(arXiv:2504.19874) — a fixed random rotation plus a per-coordinate Lloyd-Max quantizer and a
1-bit QJL residual that keeps attention scores unbiased. Data-oblivious: no calibration, no
training. The scalar-per-row overhead (norm plus residual norm) amortizes as dim grows.

Throughput (`BenchmarkTurboQuant*`, dim=512): the fast Hadamard-Rademacher rotation (O(d log m)
via the in-place Walsh-Hadamard butterfly) replaces the naive dense O(d²) rotation, cutting
compress from 165µs to 60µs per row (2.8×) and reconstruct from 43µs to 23µs (1.9×). The isolated
rotation is 119× faster (`BenchmarkRotationHadamard` 2.5µs vs `BenchmarkRotationDense` 294µs); the
QJL sketch was then also moved to its fast-JL (Hadamard) form: the full chain is now Append 165→9.9µs (16.6×) and reconstruct 43→3.0µs (14.3×) vs the original dense implementation, both stages O(d log m), with unbiasedness re-verified.

## Three-way head-to-head: goai vs llama.cpp vs vLLM (worker linux-amd64, 2026-07-18)

User directive: benchmark the professional serving engines, not just llama.cpp, and be better
than all of them. Of vLLM / TensorRT-LLM / SGLang, only **vLLM and SGLang** install on this
host (pip CUDA wheels, no nvcc/system-CUDA — TensorRT-LLM needs the full CUDA toolkit, TGI is
container-only; research-lite 3/3 cited). vLLM 0.25.1 (torch 2.11+cu130) runs on the RTX 3060
via a uv-managed Python 3.12 (system Python 3.14 has no torch wheels) with
`enforce_eager=True`, `VLLM_ATTENTION_BACKEND=TRITON_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0`
(the FlashInfer sampling kernel JIT-needs nvcc — the documented pip-only workaround). Same
TinyLlama-1.1B, same 3060, sequential/GPU-exclusive:

| metric (TinyLlama-1.1B, RTX 3060) | goai | llama.cpp | vLLM | winner |
|---|---:|---:|---:|---|
| **decode tg128 (batch=1)** | **257** (Q4_K) | 244 (Q8) | 103 (fp16) | **goai** |
| prefill pp128 (batch=1) | 5600 (f16) | 8474 (Q8) | **10729** (fp16) | vLLM |
| batched decode, n=64 aggregate | ~257* | ~244* | **4655** | vLLM |

*goai and llama.cpp are single-stream engines — no continuous batching, so aggregate ≈ the
single-stream rate. vLLM's n=16/n=64 aggregate = 1532 / 4655 tok/s.

**The honest verdict — it splits by regime:**
1. **Single-stream DECODE: goai wins all three** (257 vs 244 vs 103). vLLM's batch=1 decode is
   overhead-bound (per-token Python scheduling) — the well-known vLLM batch=1 weakness; our
   graph-captured Q4_K decode is 2.5x its rate. This is the regime a local single-user chat
   runs in, and we lead it outright.
2. **Single-stream PREFILL: vLLM wins** (10729 vs our 5600, 1.9x). This sharpens the earlier
   finding: the prefill gap is NOT the GEMM (all three use cuBLAS-class GEMMs at ~26 TFLOP/s)
   — it is vLLM's fused FlashAttention + zero-overhead scheduling. Our attention is
   cuBLAS-batched (materialized scores), not fused. THE prefill lever = fused attention +
   op-fusion on the CUDA side (booked; the Vulkan-coopmat GEMM would not have helped — it
   tops out at 9.5 TFLOP/s, below the cuBLAS rate we already have).
3. **Serving THROUGHPUT (many concurrent requests): vLLM dominates** (4655 vs ~257 at n=64,
   18x). This is a CAPABILITY goai lacks — PagedAttention + continuous batching — not a
   kernel-speed gap. Booked as its own arc; required to lead the multi-user serving regime.

So "better than all three" is TRUE today for single-stream decode, and the two remaining
fronts are precisely characterized: (a) fused-attention prefill, (b) continuous-batching
serving. Reproduce: goai `TestCUDAQ4KGraphDecodeSweep` / `TestCUDAF16PrefillSpeedAndParity`;
llama.cpp `scripts/bench-llamacpp.sh`; vLLM via the uv venv at
`~/.local/share/goai-vllm/vllm-venv` with the env flags above.

## Perf-gap analysis 2026-07-17: benchmark-driven, biggest gap = prefill (worker linux-amd64)

Full head-to-head refresh (llama.cpp b10012 Vulkan 3 reps; goai best paths; RTX 3060,
TinyLlama-1.1B, sequential runs so the GPU is never shared), ranked by gap:

| metric | goai (best path) | llama.cpp Q8 | llama.cpp Q4_K_M | goai / best-llcpp |
|---|---:|---:|---:|---:|
| **prefill pp128** | **5170** (f16-acc) | 8474 | 7633 | **0.61×** ← biggest |
| prefill pp32 | 2655 (f16-acc) | 3297 | 3338 | 0.80× |
| decode tg128 | 256.9 (Q4_K graph) | 244.0 | 326.2 | 1.05× vs Q8 / 0.79× vs Q4_K_M |

**UPDATE (same night, after the fused-QKV #157 + RoPE #159 landings):** prefill pp128
**5170 → 5600 tok/s (+8.3%, now 0.66×)**, pp32 2655 → 2905 (+9.4%, 0.88×). Post-landing
profile (51.1 ms): ffn-gemm 55.5%, attention 14.2%, qkv 11.4% (f32-harness, unfused), o 7.2%,
rope now 2.5% (was 5.8%). The remaining ladder is GEMM-bound as characterized.

Decode already **leads** llama.cpp-Q8 (1.05×); the biggest gap is **prefill pp128 (0.61×)**.
Prefill profile (`TestCUDAPrefillProfile`, seq=128, 52.9 ms): **GEMM 71.6%** (ffn 53.5% +
qkv 11.1% + o 7.0%), attention 13.7%, rope 5.8%, rmsnorm 3.1%, swiglu 1.7%. The ffn/o/down
GEMMs run cuBLAS f16-acc at ≈26.5 TFLOP/s (≈51% of the 3060's f16 peak) — near the cuBLAS
ceiling; the fundamental prefill lever (int8 MMQ, 2× tensor FLOPs) stays toolchain-blocked
(nvrtc has no `mma.h`; cuBLAS int8 measured weak on GA106, Tw60).

**Actionable GEMM-fusion lever, measure-first (`BenchmarkF16Proj_*`, M=128):** the qkv and
gate/up projections run as separate cuBLAS calls. Fusing each into one wider GEMM (same total
FLOPs):

| group | separate | fused | fused / separate |
|---|---:|---:|---:|
| qkv {2048,256,256} → 2560 | 92.1 µs (14577 GFLOP/s) | 66.1 µs (20307) | **1.39× faster** |
| gate/up {5632,5632} → 11264 | 222.1 µs (26584) | 237.3 µs (24889) | 1.07× **slower** |

Decisive split: **fuse QKV** (the tiny N=256 k/v projections waste tensor cores as separate
GEMMs; fused into N=2560 they ride along at full utilization — 1.39×), but **NOT gate/up**
(both already large and well-utilized; fusing the wider N picks a worse cuBLAS tile). QKV
fusion is the Tw55 "concurrent-projections" gap; at 11.1% of prefill it is worth ≈+3% e2e.
Landing it e2e = a fused-QKV resident f16 weight + column-split of the output, wired into the
unified-serve prefill (follow-up). gate/up fusion is now a recorded non-lever — do not build it.

**Landed + a main regression found while landing it.** The fused-QKV projection
(`ResidentBF16QKV.MatMulQKV`, parity-gated) is wired into the f16 prefill and the
unified-serve seed forward: e2e prefill seq=128 **5170 → 5259 tok/s (+1.7%)**, seq=32
2655 → 2732 (+2.9%). While validating, `TestCUDAUnifiedServePrefillHandoff` failed at
rel L1 **1.4017** — bisected (4 runs) to main commit **ac4709b** ("nlp: fix LlamaFromGGUF
missing llama-arch q/k un-permute, B67"), NOT the fusion (identical failure with the unfused
code; parent commit passes). Root cause: the B67 fix moved `LlamaFromGGUF` (the f16 stack's
weight source) to the correct un-permuted q/k convention, but the bespoke Q4_K raw-GGUF graph
decoder still carries the pre-B67 convention — each path is self-consistent, the K-cache
handoff between them now compares different channel orders. Fix owed: apply the B67 q/k
un-permute to the cuda raw-GGUF decoder (next task); the handoff gate then re-closes.

## CUDA GPU inference vs llama.cpp (worker: linux/amd64 + RTX 3060, §PERF)

The `-tags cuda` backend runs a full TinyLlama-1.1B decoder resident on an NVIDIA
RTX 3060 (12 GB), built from scratch on nvrtc kernels + cuBLAS (no nvcc — the pip
CUDA wheels ship only ptxas). End-to-end it loads the GGUF, tokenizes, decodes on
device, and detokenizes real text (`TestCUDATinyLlamaGenerate{,Sampled}`).
Industry baseline: llama.cpp `llama-bench` on the **same** GGUF + GPU via its
prebuilt **Vulkan** build (a CUDA build is impossible here — no nvcc, no Linux
CUDA prebuilt; Vulkan on NVIDIA is a first-class backend). Reproduce the industry
side with `scripts/bench-llamacpp.sh`; the goai side with
`GOEXPERIMENT=simd go test -tags cuda -bench 'TinyLlamaDecode|TinyLlamaPrefill' ./backend/cuda/`.

| metric (TinyLlama-1.1B, RTX 3060) | llama.cpp Vulkan Q8_0 | goai CUDA | goai/llcpp |
|---|---|---|---|
| decode tg (Q8 + fixed-buffer + graph + on-device argmax) | 243 tok/s | **164.7 tok/s** | 0.68× (1.48× behind) |
| prefill pp32 (f32) | 3298 tok/s | 1330 tok/s | 0.40× |
| prefill pp128 (f32) | 8389 tok/s | 2353 tok/s | 0.28× |

**REFRESH 2026-07-17** (llama.cpp b10012 Vulkan, 3 reps; goai at the cuda-q4k-mt
branch head, 5x — same machine, sequential runs so the GPU is never shared). This
HISTORICAL section's Q8/f32 numbers re-validated today: llama.cpp Q8 tg128 244.5 ±
0.4 / pp32 3311 / pp128 8501; Q4_K_M tg128 325.5 ± 0.5 / pp128 7618; goai Q8-graph
decode **207.6** (was 164.7) and f32 prefill pp32 1330 / pp128 2190 (unchanged).

NOTE these are NOT goai's best current numbers — the authoritative decode state is
the Q4_K graph scoreboard below (TinyLlama **258.5 tok/s = 1.06× ahead of
llama.cpp-Q8**, 0.79× of their Q4_K_M; the lead grows with model size to 1.19× at
7B), and prompt processing via the unified f16 batched prefill runs TinyLlama P=94
in 27.5 ms ≈ **3,420 tok/s** (vs 2190 for this section's f32 token-loop path) —
still 0.40× of llama.cpp's pp128 8501. Remaining frontiers, per the records below:
the same-class Q4_K_M decode gap (their iterative encoder + fused attention margin)
and the prefill GEMM gap (custom MMQ int8 kernels — cublas int8 rejected at +5-8%,
Tw60; f16-acc already captured, Tw61).

**Decode optimization journey** (26 → 164.7 tok/s = 6.3×, every step correctness-
gated token-for-token vs the CPU reference; each bottleneck diagnosed by
measurement, not assumption):

| step | tok/s | lever / diagnosis |
|---|---|---|
| KV-cache decode (f32, per-op alloc) | 26 | O(1)/step cache; ≈250 `cudaMallocAsync`/token |
| launch-reduction fusions | ≈26 (paired-A/B +30%) | residual-into-matmul, out-of-place RMSNorm, fused attn-softmax |
| **fixed persistent buffers** | 69 | **decode was ALLOC-bound**, not launch-bound — kill per-token allocs (2.56×) |
| CUDA graph replay | 71 | +2% — decode already mostly GPU-bound after fixed buffers |
| **Q8 quantized weights** | 154→161 | **now MEMORY-bound** — int8 = 4× less weight bandwidth (2.3×); was −20% when alloc/launch-bound (masked) |
| on-device argmax | 164.7 | +2% — 4-byte token id, not the 128 KB logit vector; confirms GPU-bound |

Rejected with data (§C3): Q4_0 (correct kernel, 6.5% L1 = 16× Q8, but no speed win
post-Q8 — decode no longer weight-bandwidth-bound — and too lossy for 1.1B greedy);
gate-up projection fusion (−4%, strided-SwiGLU coalescing); GQA pointer-array
scratch (≈1%). Key CUDA-graph gotcha found by bisection: cuBLAS-batched attention
built its pointer arrays on the **host** and memcpy'd them — the shared host buffer
is overwritten across layers during capture, so every replayed layer read the last
layer's pointers; fixed by building the pointer arrays **on device**.

Takeaway: a from-scratch Go CUDA decode reaches **within 1.48× of a mature,
hand-tuned implementation** on the same GPU + model — competitive. The remaining
gap needs a better quantized kernel (Q4_K) or flash-style attention; prefill (less
optimized) trails more because llama.cpp fuses + batches attention.

### Unified nlp/gpu API vs the bespoke graph engine (worker linux-amd64)

The bespoke engine above is a hand-tuned test harness. The public, backend-agnostic
`nlp/gpu` decoder (one `Decoder` core shared by metal, vulkan and now CUDA — `Generate`,
`Step`, and every sampler for free) drives the CUDA `Recorder` instead. What does that
API uniformity cost in throughput? `TestCUDAUnifiedVsGraphDecodeThroughput` measures both
on the **same** TinyLlama-1.1B Q8 weights in one quiet window:

| CUDA decode path | tok/s | notes |
|---|---:|---|
| unified `gpu.NewQuantCUDA` (recorder, eager submit, no graph) | 44.4 | per-op launches + full-logit D2H + host argmax each token |
| bespoke (fixed buffers + CUDA graph + on-device argmax) | 160.6 | one graph replay + device argmax per token |
| **graph / unified** | **3.61×** | the launch-bound cost of the uniform API |

The unified path is launch-bound — hundreds of un-collapsed kernel launches per token
plus a per-token host round-trip (download the whole `[1, 32000]` logit vector, argmax on
the CPU). The bespoke path collapses the launches into one replayed CUDA graph and picks
the token on-device. This is consistent with the decode journey above: CUDA graph capture
is the dominant decode lever (≈2×) and the per-token host round-trip is most of the rest.

Takeaway: the uniform API buys correctness and the entire `Generate`/sampler surface for
free at ≈0.28× of peak — a legitimate trade. Recovering peak means wiring graph capture
into the shared `nlp/gpu` `Decoder` (a capture hook in `decoder.go`); the CUDA recorder
already submits eagerly onto one stream, which is the capturable shape.

### T631 CPU-offload viability (ADR-0021 measurement gate, worker linux-amd64)

To run a model that EXCEEDS device VRAM, T631 would offload the overflow layers to
the amd64 CPU-SIMD backend (llama.cpp-style partial offload). `TestT631OffloadViability
Probe` measures the per-token cost first (TinyLlama-1.1B, RTX 3060 vs the amd64 CPU):

| layers offloaded to CPU | decode tok/s | vs all-GPU |
|---|---|---|
| 0 (all GPU) | 164.7 | 100% |
| 1 | 30.1 | 18% |
| 2 | 16.5 | 10% |
| 4 | 8.7 | 5% |
| 8 | 4.5 | 3% |

Per layer: CPU-SIMD ≈27.5 ms vs GPU-Q8 ≈0.28 ms → **CPU ≈99× the GPU per layer**.
So even one offloaded layer becomes the bottleneck. VERDICT: CPU-SIMD offload is
FUNCTIONAL (runs >VRAM models with no hard OOM) but throughput collapses fast — T631
must spill the MINIMUM overflow layers, keeping the hottest ones on the GPU. Caveat:
this is the f64 `nlp.Llama` CPU path vs the Q8 GPU path; a Q8/f32 CPU offload path
would narrow the ratio (though offloaded layers would still dominate).

REFINED with the OPTIMIZED f32 SIMD GEMM (the offload path a real T631 would use,
not the f64 `nlp.Llama` path): CPU ≈8.2 ms/layer → **≈30× the GPU per layer** (vs
99× for f64 — the SIMD GEMM is ≈3× faster). Offload N=1 → 72 tok/s (44% of all-GPU),
N=2 → 46 (28%), N=4 → 27 (16%). So with the optimized f32/Q8 offload path, spilling
1-2 layers stays usable — **T631 is genuinely practical for models slightly over
VRAM**, not just a hard-failure fallback. (Matmul-only estimate; real T631 adds the
CPU attention/norm + the device↔host transfer at the split boundary.)

## amd64 SIMD decode-GEMV parallelism (worker linux-amd64)

The `GOEXPERIMENT=simd` F32 GEMM path (`gemm_simd.go`, archsimd/AVX) is amd64-only, so
these numbers can only be measured on the amd64 worker (the M2 dev machine is ARM and
cannot compile the path). The small-m branch (m ≤ 3 — the **decode GEMV** shape, one
token × the weight matrix) parallelizes over COLUMN blocks because there are too few rows
to split. A GEMV is memory-bandwidth-bound (each B element is read once, no reuse), so its
throughput scales with the number of cores streaming B — the column-block size must yield
≈one block **per worker**.

It previously used a fixed 512-column block, giving only `ceil(n/512)` blocks — e.g. **4**
for the common `n=2048`, leaving 12 of 16 cores idle. Sizing the block to ≈`n/workers`
(floored to a whole 32-wide tile, capped at 512 to keep each worker's `k×jblk×4B` B slice
L2/L3-friendly) puts every core to work:

| decode GEMV `[1,2048]·[2048,2048]`, 16 cores | GFLOP/s |
|---|---:|
| fixed 512-col blocks (4 workers) | 14.4 |
| adaptive ≈`n/workers` blocks (16 workers) | **27.5** (+90%) |

The fits-in-tile GEMM path (m ≥ 4) is untouched — `MatMul/512` stays ≈230 GFLOP/s,
`512×2048×8192` ≈200 GFLOP/s. The block ranges stay disjoint, so the result is
bit-identical (parity vs the reference holds at every n, `TestGemmSmallMCrossReference`).

### amd64 SIMD medium-m GEMM: 2D tile×column grains (worker linux-amd64)

The same amd64-only F32 path had a second gap: the m ≥ 4 dispatch (the 4-row register
tile, which reuses each B load across 4 rows) parallelised over **rows**. A worker handed
1–3 leftover rows can't form a 4-row tile and falls to the no-reuse single-row remainder,
and when `m < 4·cores` most cores sit idle — so **batched/speculative decode and chunked
prefill** (m ≈ 4–48) ran far below peak. Grain over **4-row tiles** instead, and — when
there are fewer tiles than workers — split **columns** too, so every core always runs a
full 4-row tile with B-reuse:

| `[m,2048]·[2048,2048]`, 16 cores | row-parallel | 2D tile×col |
|---|---:|---:|
| m=4 | 15 | **73** |
| m=8 | 21 | **79** |
| m=16 | 31 | **94** |
| m=32 | 35 | **101** |
| m=48 | 38 | **119** |
| m=64 | 112 | 112 |
| m=512 | 230 | 233 |

2.5–4.9× across m=4–48, on the large-k down-proj shape too (m=32 `[32,5632]·[5632,2048]`
28 → 74), with the large-m GEMM (m=512) and the m=1 GEMV path unchanged. Each (tile,column)
range writes a disjoint C region and accumulates each `C[i][j]` in one ascending-p pass, so
the result is bit-identical — parity vs the reference holds across m and odd n
(`TestGemmMediumMCrossReference`).

## Vectorized Q8 GEMV: closing the decode bandwidth gap (worker linux-amd64)

The scale sweep below showed decode is **weight-bandwidth-bound** and goai trailed llama.cpp
≈1.4–1.5× there. Profiling the hot kernel — the resident-Q8 GEMV (one warp per output row,
the 7 projections of every decode step) — found it **bandwidth-inefficient**:
`[1,2048]·[2048,2048]` ran at 43 µs ≈ 108 GB/s, only **≈30 % of the RTX 3060's 360 GB/s
peak**. The inner loop issued **scalar 1-byte int8 loads** (32 B per warp transaction).

Vectorizing it — each lane loads an `int32` (4 packed int8 → a 128 B coalesced warp
transaction) plus a `float4` activation, so a step covers 128 contraction elements with 4×
fewer, 4× wider weight loads (the 128-element window spans 4 of the per-32 scale blocks, so
lane *l* uses scale block *l*/8) — with a scalar fallback for `K % 128 ≠ 0`:

| metric (clean same-window A/B) | scalar | vectorized |
|---|---:|---:|
| isolated GEMV `[1,2048]·[2048,2048]` | 43 µs | 38.5 µs (+12 %) |
| **end-to-end TinyLlama Q8 graph decode** | 161.4 tok/s | **193.2 tok/s (+19.7 %)** |

The end-to-end gain exceeds the single-shape number because a real decode step is dominated
by the *larger*-K GEMVs (5632-wide down-projection, 32000-wide output head) where the wider
loads help more. The result is **numerically identical** (Q8 == f32 token-for-token, Qwen
fixed-buffer == alloc, all scales still pass — same arithmetic, just wider loads). This
closes a large part of the gap: TinyLlama decode goes from 0.68× to **0.79×** of llama.cpp
(1.48× → 1.26× behind), and every Q8 decode (Llama + Qwen, all scales) benefits.

A follow-up widened the weight load again — `int4` (16 B/lane, 512 contraction elements per
step) for `K % 512 == 0`, keeping the **same** warp count (unlike a wider *output* tile) so
occupancy is preserved — for another **+2.8 %** (decode 193.3 → 198.8 tok/s, same-window
A/B; cumulative from the scalar baseline: 161.4 → 198.8, **+23.2 %**). Two output rows per
warp was tried and **rejected**: flat in isolation but −4 % end-to-end, because halving the
warp count starves the small-N key/value projections and costs occupancy.

**How close to the ceiling?** A *clean device-only* bandwidth probe (kernel only, no D2H
download — the single-shape `[1,2048]²` µs figure above is dominated by a per-call download
and understates the kernel) shows the optimized GEMV runs each real projection shape at
**70–92 % of the RTX 3060's 360 GB/s peak**:

| projection (Q8, `[1,K]·[K,N]`) | GB/s | % of peak |
|---|---:|---:|
| q/o `2048·2048` | 253 | 70 % |
| gate/up `2048·5632` | 306 | 85 % |
| down `5632·2048` | 286 | 79 % |
| output head `2048·32000` | 330 | **92 %** |

So the GEMV is now **near its bandwidth ceiling** — a split-K restructure would chase at most
the ~10–30 % headroom on the *smallest* projection, the least impactful. The residual decode
gap vs llama.cpp is therefore **not** the GEMV; it is attention/overhead. That redirects any
further decode optimization away from the projections and toward fused attention.

## goai CUDA vs llama.cpp Vulkan across model scales (worker linux-amd64)

The single-model TinyLlama comparison (above) extends to a scale + family sweep, all on the
same RTX 3060, **both sides Q8_0** (a fair match — goai's Qwen/TinyLlama decode path runs
resident Q8, same as llama.cpp), goai on its optimized fixed-buffer + CUDA-graph decode,
llama.cpp `llama-bench -ngl 99` (`scripts/bench-llamacpp.sh`). Decode = tg128 tok/s:

Numbers below are **after** the vectorized/int4 Q8-GEMV work (the earlier `271/165/111/62`
snapshot predated it); every scale was re-measured on the same box. Decode = tg128 tok/s:

| model | params | goai CUDA (Q8, graph) | llama.cpp Vulkan (Q8) | goai / llama.cpp |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.63 B | **316** | 306 | **1.03×** (goai faster) |
| TinyLlama-1.1B | 1.10 B | 199 | 244 | 0.81× |
| Qwen2.5-1.5B | 1.78 B | 140 | 166 | 0.84× |
| Qwen2.5-3B | 3.40 B | 77 | 87 | 0.89× |

Reading: a from-scratch Go CUDA decoder now lands **within 1.0–1.23×** of a mature,
hand-tuned engine across a 5× parameter range and two model families — and is **faster at
0.5B** (1.03×), where decode is launch-bound and goai's CUDA-graph capture (one replayed
program per token) shines. The GEMV bandwidth work closed most of the earlier gap, and it
helped the **larger** models most (Qwen-3B +25%, from 0.71× to 0.89×) because they are more
weight-bandwidth-bound — exactly where the vectorized quant GEMV pays off. The residual
≈1.1–1.23× on the bigger models is the last of the kernel-quality gap (attention fusion +
the final slice of GEMV bandwidth), not an architectural one. (llama.cpp prefill pp32/pp128
still scales harder — e.g. Qwen-3B 1098/3452 vs goai's fewer-but-larger cuBLAS launches —
the documented flash/fused-attention **prefill** gap, a separate lever from decode.)

## Q4 across scales: goai takes the Q8 lead, Q4_K stays ahead (worker linux-amd64)

The asymmetric-Q4 decode path (PERF-Q4/PERF-Q4-DECODE: per-32-block f32 scale+min,
warp-per-output GEMV, +23% over Q8 on TinyLlama) extended to every Q4-eligible model —
including **Mistral-7B-Instruct-v0.2, the first production-size 7B on the engine** —
plus the *fair* same-precision-class llama.cpp comparison (Q4_K_M files requantized
locally with `llama-quantize --allow-requantize`, benched with `llama-bench -ngl 99`,
same RTX 3060). Decode tg128-equivalent tok/s, greedy, coherence-gated:

| model | goai Q8 | goai Q4 | Q4/Q8 | llama.cpp Q8 | llama.cpp Q4_K_M | goai-Q4 / llcpp-Q8 | goai-Q4 / llcpp-Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyLlama-1.1B | 199 | 243.6 | +23% | 244 | 328.0 | 1.00× | 0.74× |
| Qwen2.5-1.5B | 140.5 | 167.9 | +20% | 166 | 214.9 | 1.01× | 0.78× |
| Qwen2.5-3B | 77.8 | 96.9 | +25% | 87 | 121.9 | **1.11×** | 0.79× |
| Mistral-7B | 37.4 | 47.0 | +26% | 41.6 | 59.1 | **1.13×** | 0.80× |

(Qwen2.5-0.5B is Q4-ineligible: dim=896 fails the Q4 kernel's K%256 constraint — and is
the least weight-bound model, where Q4 pays least.)

Three results:

1. **goai-Q4 ≥ llama.cpp-Q8 at every scale, and the lead GROWS with model size**
   (1.00× → 1.13×): exactly the weight-bandwidth story — the bigger the model, the more
   decode is weight-bound, the more halving weight bytes pays. The PERF-Q4-DECODE
   prediction ("Q4 beats llama.cpp-Q8 on the larger weight-bound models") is confirmed
   with measurements, not extrapolation.
2. **Same-class Q4 comparison is honest and open**: llama.cpp's Q4_K_M stays
   1.25–1.35× ahead of goai's asymmetric Q4 at similar weight bytes (7B: 4.07 GiB
   Q4_K_M vs ≈3.9 GB asymmetric Q4) — the same kernel-quality margin (quant-GEMV +
   attention fusion) seen in the Q8 sweep, now at Q4. Closing it needs a Q4_K-class
   super-block scheme and/or fused attention, not more of the same GEMV.
3. **A real 7B runs end-to-end on the 12 GB card**: Mistral-7B loads via `gguf.ReadRaw`
   (per-tensor dequantize→requantize→upload — a fully materialized f32 7B would need
   28 GB host RAM; the raw path peaks ≈6 GB), decodes coherently at both precisions,
   Q8 37.4 / Q4 47.0 tok/s. Per-run quality gate: greedy answer to "The capital of
   France is" must contain "Paris" — which caught a REAL bug: the §B59 tokenizer defect
   (Viterbi over merge-rank scores fragmenting prompts) produced fluent-but-derailed
   text at BOTH precisions and was invisible to every parity test. End-to-end
   generation checks guard a failure class that logit-level comparisons cannot see.

Repro: `TestCUDAMistral7BQ4QualityAndSpeed` / `TestCUDAQwenQ4QualityAndSpeed`
(backend/cuda, `-tags cuda`, models under `models/`), llama.cpp side per
`scripts/bench-llamacpp.sh` conventions (b10012 Vulkan).

### Q4_K resident: the ggml-standard super-block format (Tw42)

`ResidentBQ4K` keeps weights in ggml's own Q4_K super-block layout (144 B per 256
weights = 0.5625 B/w: f16 scale-of-scales + packed 6-bit sub-scales/mins + nibbles) and
dequantizes in-kernel — half of Q8's bytes, 25% fewer than the asymmetric Q4, and
byte-compatible with Q4_K_M GGUF tensors (a Q4_K weight from a llama.cpp file uploads
as-is: gguf's `[out,in]` row-major block order is exactly the GEMV layout). Same run,
three precisions (decode tok/s | greedy agreement with Q8 over 24 tokens):

| model | Q8 | asym Q4 | **Q4_K** | Q4 agree | **Q4_K agree** |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 140.2 | 168.3 | **171.2** | 22/24 | 7/24 |
| Qwen2.5-3B | 77.9 | 96.8 | 96.1 | 1/24 | 2/24 |
| Mistral-7B | 37.4 | 47.1 | **48.1** | 2/24 | **24/24** |

The 7B line is the headline: **Q4_K is the fastest precision AND token-for-token
identical to Q8 over the whole run** — at 7B the format's 6-bit affine sub-scales
absorb the 4-bit noise almost entirely, while halving Q8's weight traffic. goai-Q4_K
at 7B (48.1) beats llama.cpp-Q8 (41.6) by 16% and stands at 0.81× of llama.cpp's own
Q4_K_M (59.1). Smaller models diverge more (the simple non-iterative encoder — ggml
uses an iterative best-fit; encoder quality is the follow-up lever).

Kernel lesson (two measured rounds, 73→78→96 tok/s at 3B): the first Q4_K kernel was
COMPUTE-bound, not bandwidth-bound — every lane redundantly decoded the same f16
scales (64 branchy decodes per super-block per warp). Cooperative decode (lanes 0–7 +
`__shfl` broadcast) bought +7%; the big win (+23%) was making the decode **branch-free**
(f16 via the ×2^112 multiply-rebias trick — exact for subnormals — and unconditional
`get_scale_min(lane&7)` on all lanes). Rule for every future in-kernel format decoder:
no branches in the hot loop, even lane-uniform ones — their serial scalar body stalls
the whole warp. Parity is gated structurally: the test reference dequantizes the SAME
blocks the kernel reads, so the tolerance (1e-5) covers only f32 summation order, never
the quantization error.

## The decode scoreboard: Q4_K on the graph path vs llama.cpp (worker linux-amd64)

The authoritative decode numbers after the full Q4_K + CUDA-graph arc
(`TestCUDAQ4KGraphDecodeSweep`, tg128-equivalent, warm, on-device argmax; llama.cpp
Vulkan baselines as recorded earlier on the same RTX 3060):

| model | goai Q4_K graph | llama.cpp Q8 | llama.cpp Q4_K_M | vs their Q8 | vs their Q4_K_M |
|---|---:|---:|---:|---:|---:|
| TinyLlama-1.1B | **258.4** | 244 | 328.0 | **1.06×** | 0.79× |
| Qwen2.5-1.5B | **175.0** | 166 | 214.9 | **1.05×** | 0.81× |
| Qwen2.5-3B | **98.4** | 87 | 121.9 | **1.13×** | 0.81× |
| Mistral-7B | **49.6** | 41.6 | 59.1 | **1.19×** | 0.84× |

(Refreshed after the Tw52 flash-attention switch — TinyLlama +3.6% at the sweep's short
window; the flash win is far larger at long context, see the flash section below.)

**Re-validated 2026-07-16 (post-Tw73, current main, llama.cpp b10012 Vulkan on the RTX 3060):**
TinyLlama decode tg128 — goai Q4_K graph **258.5** tok/s vs llama.cpp Q8 **245.4** (**1.05×**, win
holds) vs llama.cpp Q4_K_M **325.5** (0.79×, same-class ceiling). Within measurement noise of the
table above — the Tw62–73 arc (quant coverage + small-block decode-speed + grid-codebook mechanism)
added formats and sped up the transaction-bound quants without touching the Q4_K graph-decode path,
so the core scoreboard is unchanged and current. (Reproduce: `scripts/bench-llamacpp.sh
models/…q8_0.gguf` for the llama.cpp side, absolute model paths; `TestCUDAQ4KGraphDecodeSweep` for goai.)

**goai now leads llama.cpp-Q8 at every scale, and the lead grows with model size**
(1.02× → 1.19×) — the weight-bandwidth story playing out in goai's favor: the more
weight-bound the model, the more the 0.5625 B/w Q4_K format and near-ceiling GEMV pay.
Against llama.cpp's own Q4_K_M the gap is a consistent 0.76–0.84× (their iterative
encoder + fused attention margin). Graph-capture gains concentrate at small scales
(TinyLlama eager 199 → graph 249; 3B is GPU-bound either way — consistent with the
documented +29%/+10% graph-speedup-by-size curve).

## Flash decode attention: GQA K/V sharing beats the cuBLAS chain (worker linux-amd64)

The decode attention was a 3-kernel chain (batched QKᵀ → fused scale/causal/softmax →
batched ·V) — already at the K/V read bandwidth limit (~90µs/layer at 2048 context on
TinyLlama), but that limit INCLUDES an 8× inefficiency: batched GEMM re-reads each kv
head's K/V once per query head of its GQA group. A kernel can share those reads; cuBLAS
structurally cannot. `cu_gqa_flash_dpos` (flash decoding): one block per (kv head, key
chunk) stages K/V tiles into shared memory ONCE for all `group` query heads, online
softmax (lane-per-key batches, warp-level m/l/acc state), split-K partials merged by a
tiny second kernel. Graph-capturable (device-position causal limit, capture-constant
chunking), parity ≤1e-5 vs the chain across GQA/MQA/MHA shapes, pos=0, and 2048 depth.

TinyLlama-1.1B Q4_K graph decode, interleaved A/B pairs (RTX 3060, §V22):

| context | 3-kernel chain | flash | Δ |
|---|---:|---:|---:|
| 160 (sweep window) | 249.0–250.2 | 257.0–259.5 | **+3.5%** |
| ~2004 (2048 cache) | 168.2–168.4 | 211.4–213.0 | **+26%** |

The win grows with context exactly as the traffic model predicts (K/V bytes ∝ ctx, cut
8× on TinyLlama's 32q/4kv). Long context was the engine's softest spot — the 249→168
tok/s fade to 2k ctx is now 249→212 (−15% instead of −33%).

Two simpler fusions were BUILT, measured, and rejected first (§V22 measure-first): a
one-block-per-q-head fused kernel with the whole QKᵀ+softmax+·V in one launch lost to
the chain at every depth — v1 (fp64 output accumulation: GeForce fp64 is 1/64 rate) 74
tok/s @2k, v2 (f32, warp-partitioned output) 102 vs the chain's 168. Lesson: the chain
was never launch-bound inside a captured graph; only the structural K/V-sharing win
(which needs the flash organization) beats it. Both rejected kernels were removed.

### f16 KV cache: memory win, honestly NOT a speed win (Tw53)

With the flash kernel in place, the obvious next lever was halving K/V bytes (f16
storage, f32 compute — `KVCacheF16` + `cu_gqa_flash_f16_dpos`, round-to-nearest append,
tiles converted in shared so conversion is amortized over the GQA group). MEASURED
FLAT: interleaved A/B at ctx≈2004 gives f16 209.9–210.3 vs f32 211.8–212.9 tok/s (≤1%,
noise). The traffic model says why: after the 8× GQA sharing, K/V global reads are only
≈11µs of the flash kernel's ≈34µs/layer at 2k — the rest is compute and tile staging,
so halving the bytes moves ~2%. The hypothesis "attention is K/V-read-bound" died with
the very kernel that made it true before.

The f16 cache still lands, as an OPT-IN (`GOAI_CUDA_KV=f16`): quality gates are
UNCHANGED (Qwen text and agreement identical to the f32 cache; kernel parity 2.2e-4),
and the KV VRAM halves — the capacity lever for longer contexts on the 12 GB card.
llama.cpp defaults to f16 KV, so goai's scoreboard numbers (f32 cache) carry a small
built-in handicap and win anyway. f32 stays the default: exactness at zero cost.

Also measured this arc: the prefill profile (`TestCUDAPrefillProfile`, seq=128) puts
attention at 13.8% and the FFN GEMMs at 53.8% of prefill — a flash PREFILL kernel has
a ≤14% ceiling and is parked; the prefill gap to llama.cpp is a GEMM-utilization story.

## Unified serving: batched f16 prefill feeding the Q4_K decoder (worker linux-amd64)

The engine's last structural serving weakness was prompt processing: the graph decoder
consumed prompts token-by-token at decode speed. The unified path runs the prompt
through the f16 tensor-core prefill stack ONCE (batched), appends each layer's post-RoPE
K/V rows into the Q4_K decoder's caches (positions 0..P-1), and greedy decode continues
from position P. Prompt-processing wall time (RTX 3060, warm, §V22):

| model | P | decode-path prefill | f16 batched | speedup | seeded-vs-decode K rows (rel L1) |
|---|---:|---:|---:|---:|---:|
| TinyLlama-1.1B | 94 | 533.5 ms | 27.5 ms | **19.4×** | 0.0087 |
| Qwen2.5-1.5B | 33 | 342.6 ms | 20.1 ms | **17.1×** | 0.0023 |
| Qwen2.5-3B | 33 | 351.5 ms | 35.3 ms | **9.9×** | 0.0078 |

The load-bearing gate is the CACHE-CONTENT comparison (last column): the f16-seeded
rows match what the decode path itself writes for the same prompt to within the
f16-vs-Q4_K projection-precision delta — proving the handoff position- and
value-correct without depending on model behavior. (Token-sequence gates mislead here:
a 1.1B babbles identically in both paths on long greedy prose, and one precision-flipped
argmax sends the two token streams on different but equally valid trajectories — at 3B
the unified continuation is in fact token-for-token equal to pure decode.) Both model
families run with the f16 and Q4_K stacks resident simultaneously (3B ≈ 7.9 GB); a 7B
stays decode-only on 12 GB (f16 weights alone would need 14.5 GB).

Repro: `TestCUDAUnifiedServePrefillHandoff` / `TestCUDAUnifiedServeQwen` (backend/cuda,
`-tags cuda`).

## Prefill f16-accumulate: +21% from a GeForce half-rate lever (worker linux-amd64, Tw60/61)

The prefill gap to llama.cpp (≈4× at pp128) is a GEMM-throughput gap (FFN GEMM = ~54% of
prefill, `TestCUDAPrefillProfile`). Two measure-first probes settled how to close it.

**int8 via cublas — rejected (Tw60).** `cublasGemmEx` int8 (`CUDA_R_8I` / `COMPUTE_32I`) and
`cublasLt` with heuristic algo selection both give only +5-8% over f16, capping at ~24 TOPS
≈ 23% of the 3060's int8 peak while f16 already runs at ~88% of *its* peak. cublas cannot
deliver an int8 2× on GA106 for prefill shapes — llama.cpp's int8 lead needs custom MMQ
kernels (deferred). The cublasLt scaffolding was discarded.

**f16 accumulate — the win (Tw61).** GeForce/GA10x runs FP32-accumulate tensor ops at *half*
rate, so switching the prefill GEMM to `CUBLAS_COMPUTE_16F` (f16 accumulate) is a big win.
Isolated GEMM (GFLOP/s, RTX 3060, M=128 prefill shapes):

| shape | f32-acc | f16-acc | speedup |
|---|---:|---:|---:|
| qkv 2048×2048 | 9957 | 20690 | **2.06×** |
| gate/up 2048×5632 | 17129 | 26543 | 1.55× |
| down 5632×2048 | 15927 | 24725 | 1.55× |

End-to-end on the real TinyLlama prefill (`TestCUDAF16PrefillSpeedAndParity`, f16 tensor-core
path, `GOAI_CUDA_F16ACC` toggle):

| seq | f16-acc off | f16-acc on | e2e |
|---|---:|---:|---:|
| 32 | 2264 tok/s (1.56×) | 2679 tok/s (1.84×) | +18% |
| 128 | 4217 tok/s (1.69×) | **5114 tok/s (2.05×)** | **+21%** |

(tok/s and the ×-factor vs the f32-Sgemm prefill.) Accuracy holds: the parity test passes with
f16 accumulate, and the unified-serve handoff K-cache match is rel L1 **0.0088** vs the
**0.0087** f32 baseline — f16 accumulation adds essentially no error beyond the f16-weight
rounding the prefill already does (synthetic GEMM norm-rel-RMS 2-5e-3). Implementation:
`cu_matmul_f16w_acc16` (f16-acc GEMM → f16 scratch → `cvt_f16_f32` back to f32, residual-add
for beta=1), gated into `ResidentBF16` via `GOAI_CUDA_F16ACC=1`. **Opt-in** — the lever is
GeForce-specific (datacenter GPUs run f32-accumulate at full rate, so f16-accumulate there
only costs precision); a default-on with GPU-class detection is the follow-up.

Repro: `go test -tags cuda -run '^$' -bench BenchmarkF16acc ./backend/cuda/`;
`GOAI_CUDA_F16ACC=1 go test -tags cuda -run TestCUDAF16PrefillSpeedAndParity ./backend/cuda/`.

Tw62 made this **default-on for GeForce** (`cu_gpu_is_geforce`, `cudaDeviceProp.name`);
`GOAI_CUDA_F16ACC=1/0` still overrides. Env-unset now auto-selects f16-accum: prefill
seq=128 **5178 tok/s (2.09×)** vs forced-off 4227 (1.70×). (PR #113.)

### Quantized M-tiled GEMM does NOT belong on the prefill path — measured, decisive (worker linux-amd64, measure-first)

After the M-tiled weight-read-once quantized prefill kernels landed (PR #151, 1.3–2.9× vs the
per-row GEMV at M=8–64), the obvious question was whether keeping weights quantized on the
prefill path (Q4_K = 0.5625 B/weight, no dequant) could beat the f16 tensor-core GEMM
(2 B/weight but Ampere tensor cores) at real prefill batch sizes. **A/B at matched M=128 and
identical [M,K,N] shapes** (RTX 3060, 100×; Q4_K `benchQ4KM` vs `benchF16acc` a16):

| shape | Q4_K M-tiled | f16-acc tensor-core | f16 / Q4_K |
|---|---:|---:|---:|
| gate/up 2048×5632 | 1617 GFLOP/s | 26513 | **16.4×** |
| down 5632×2048 | 1427 | 24094 | **16.9×** |
| qkv 2048×2048 | 1451 | 20059 | **13.8×** |

Decisive: f16 tensor-core prefill beats quantized M-tiled by **14–17×** at M=128. Why —
at M=128 the Q4_K kernel reads weights at only **3.1–3.6 effective wGB/s** (far below the
3060's ≈360 GB/s), i.e. it is **no longer weight-bandwidth-bound**; it sits at its scalar-FMA
compute ceiling (~1500 GFLOP/s, essentially flat from M=64), which is an order of magnitude
under the tensor-core rate. The weight-BW advantage that makes quantized GEMV win at decode
(M=1) and small batch (M=8–64) has fully evaporated by M=128.

Conclusion (prevents a wrong build): the M-tiled quantized kernels are correctly scoped to the
**M=8–64 decode-batch / speculative regime**, NOT prefill. The prefill path must stay f16
tensor-core (or the toolchain-blocked int8 MMQ). Do not wire quantized M-tiled GEMM into e2e
prefill. Permanent A/B benches: `BenchmarkQ4KM128_*` (matches `BenchmarkF16acc_*`).

## Prefill attention is O(seq²), but the lever is CLOSED — flash and f16-GEMM both rejected (worker linux-amd64, Tw63/64/65, measure-first)

With the GEMM lever cashed (f16-accumulate, above), the next prefill bottleneck is the
attention op itself. The recorder prefill path materializes the full `[heads,seq,seq]`
scores buffer to global memory (`cu_gqa_scores` → `cu_attn_softmax` → `cu_gqa_out`, three
launches) — O(seq²) work and bytes, while every GEMM is O(seq). So attention's *share* of
prefill must rise with context. Measured before committing to a flash-prefill kernel
(`TestCUDAPrefillAttnScaling`, real TinyLlama-1.1B, RTX 3060, per-op sync-bracketed so the
share is the signal, not the inflated absolute ms):

| seq | prefill | tok/s | attention | attn share |
|---|---:|---:|---:|---:|
| 128 | 51.8 ms | 2473 | 7.3 ms | 14.1% |
| 256 | 102.1 ms | 2508 | 19.7 ms | 19.3% |
| 512 | 230.1 ms | 2225 | 67.3 ms | **29.3%** |
| 1024 | 581.9 ms | 1760 | 249.6 ms | **42.9%** |

The curve is the decision: at chat-length prefills (512–1024 tokens) attention is 29–43% of
the wall and climbing, and whole-prefill throughput *falls* (2473 → 1760 tok/s) precisely
because the O(seq²) materialize-scores path outgrows the linear GEMMs. At seq=128 it is only
14% — which is why the earlier SPEC EV note ("modest at short ctx") was right and also why it
is now the top remaining lever once context grows.

**Flash-prefill probe — built, measured, REJECTED (Tw64).** The obvious attack is a fused
flash-attention-2 forward (online softmax, no `[heads,seq,seq]` materialization). Two versions
were built and validated exact (parity to the per-head double-precision softmax reference at
5e-3 over 8 configs incl. hd=128/GQA/causal+full), then A/B-timed against the materialized path
(TinyLlama attn shape qHeads=32 kvHeads=4 hd=64):

| seq | materialized | naive flash | Br×Bc-tiled flash |
|---|---:|---:|---:|
| 128 | 0.32 ms | 0.42 ms (0.77×) | 0.48 ms (0.67×) |
| 512 | 2.70 ms | 6.17 ms (0.44×) | 6.62 ms (0.41×) |
| 1024 | 8.74 ms | 23.4 ms (0.37×) | 24.9 ms (0.35×) |

Both flash kernels are **~2.8× slower**, and Br×Bc tiling (K/V staged in shared, reused across
a tile of query rows) did **not** help — proof that the bottleneck was never memory traffic.
The materialized path runs QKᵀ and PV as cuBLAS-batched GEMMs at ≈1 TFLOP/s (≈8% of the 3060
f32 peak); a hand scalar warp kernel (per-key serial dot products + shuffles) tops out ~2.8%.
Even cuBLAS *f32* Sgemm (no tensor cores) beats a scalar flash ~3×; the attention is
GEMM-compute-bound, not memory-bound, at seq≤1024/hd=64, so fusion saves nothing. **Verdict
(twice confirmed):** a scalar online-softmax flash cannot beat cuBLAS-batched attention on this
stack — beating a hand kernel would need tensor-core MMA (WMMA), which the NVRTC-without-`mma.h`
build blocks (same wall as int8-via-cublas, Tw60).

**The opposite direction — f16 tensor cores on the materialized GEMMs — also REJECTED (Tw65).**
The materialized attention GEMMs (`cu_gqa_scores`, `cu_gqa_out`) run as f32 `cublasSgemm` (no
tensor cores), so the natural idea was to convert them to f16 `cublasGemmEx` (the Tw61
prefill-GEMM tensor-core path, not blocked). Measure-first probe (`BenchmarkAttn*`) at the
actual attention shapes killed it — f16 tensor cores give no gain there:

| shape | f32 Sgemm | f16 tensor-core |
|---|---:|---:|
| QKᵀ 512 (K=hd=64) | 2983 | 2975 GFLOP/s (tie) |
| QKᵀ 1024 (K=hd=64) | 4391 | 4535 (+3%) |
| PV 512 (N=hd=64) | 2280 | **2145 (−6%)** |
| PV 1024 (N=hd=64) | 3608 | **3488 (−3%)** |

The Tw61 win was on large-K FFN GEMMs (K=2048–5632); attention's tiny K=hd=64 (QKᵀ) and skinny
N=hd=64 (PV) don't fill enough MMA tiles to amortize the f32→f16 conversion, and f16 even loses
on the skinny PV. **Thread closed:** all three attack vectors on prefill attention are dead —
hand scalar flash (2.8× slower), and f16 tensor-core GEMM (no gain) — leaving the materialized
f32-Sgemm attention already at the practical floor on this hardware. The 43% @seq1024 attention
share is largely irreducible with available tools, analogous to the Tw56–59 decode-GEMV Pareto
ceiling. Repro: `go test -tags cuda -run '^$' -bench BenchmarkAttn ./backend/cuda/` and
`go test -tags cuda -run TestCUDAPrefillAttnScaling ./backend/cuda/`.

## Q4_K decode-GEMV bandwidth: the small-N occupancy cliff (worker linux-amd64, Tw55(b) floor measurement)

Before building Tw55 slice (b) ("concurrent QKV streams in graph capture") the §V22 rule
demands measuring the floor. `BenchmarkGemvQ4K_*` (synthetic weights, warm, RTX 3060,
peak DRAM ≈ 360 GB/s) times the warp-per-output Q4_K GEMV at every decode shape and
reports achieved weight-read bandwidth:

| shape (K×N) | role | ns/op | GB/s | % of 360 GB/s peak |
|---|---|---:|---:|---:|
| 2048×256 | GQA **k/v** proj | 4851 | 60.8 | **17%** |
| 2048×2048 | **q / o** proj | 14154 | 166.7 | 46% |
| 2048×5632 | ffn gate / up | 33000 | 196.6 | 55% |
| 5632×2048 | ffn down | 34266 | 189.3 | 53% |
| 2048×32000 | vocab head | 169105 | 218.0 | 61% |

Efficiency scales monotonically with N — the kernel is **latency-bound, not
bandwidth-saturated, at small N**: one warp per output row, so N=256 launches only ~256
warps for 28 SMs and cannot hide DRAM latency, while N=32000 saturates and reaches 61%.

**This refutes the booked mechanism.** Concurrent QKV streams cannot help: (1) the Q GEMV
(N=2048, ~46%) already oversubscribes the GPU, so K/V have no idle SMs to overlap into,
and (2) overlapping three kernels leaves each still reading at its own efficiency — the
starved N=256 K/V rows stay at 17%. The real lever the data points to is **occupancy via
weight fusion**: concatenate wq|wk|wv into one N=2560 GEMV. That lifts the 17%-efficient
K/V rows into the ~46%+ regime and reads the shared activation once. Per-layer arithmetic:
q(14154)+k(4851)+v(4851) = 23856 ns → one N=2560 GEMV ≈ 17.7 µs at Q's 46%, saving
≈6.2 µs/layer × 22 layers ≈ 4% decode.

**Built and measured — it pays.** `fuseQKVQ4K` stacks the dequantized wq|wk|wv rows,
requantizes once into a single Q4_K weight, and the raw decoder issues one
N=(heads+2·kv)·hd GEMV; dq/dk/dv are zero-copy `(*DeviceF32).View`s into the combined
output. Because the first Nq stacked rows encode byte-identically to wq alone, the fused
GEMV is bit-exact per row — `TestCUDAQKVFuseTokenParity` confirms 24/24 tokens identical.
The interleaved A/B (`TestCUDAQKVFuseSpeedAB`, 5 reps) lands at fused **265.4** vs separate
**256.0 tok/s = +3.7%** @TinyLlama-1.1B — close to the estimate, and a genuine win where
the Tw55(a) SwiGLU-epilogue fusion was −0.9%. Opt-in via `GOAI_CUDA_QKV_FUSE=1` (Q4_K +
no-bias path for now; generalization to Q8 / qwen2 bias / the production `nlp/gpu` decoder
is booked as Tw57). Same finding sizes the bigger FFN opportunity: gate/up/down are ~73%
of decode time at only ~53% of peak — the larger, harder lever (a genuine memory-schedule
rewrite, e.g. split-K), tracked as Tw56.

**The occupancy-cliff law (confirmed by A/B).** Applying the *identical* fusion to the FFN
gate+up (`GOAI_CUDA_GATEUP_FUSE=1`: `ffn_gate|ffn_up` → one N=2·hidden GEMV, then SwiGLU
over the halves; parity 24/24) gives only **+1.1%** (258.3 vs 255.6 tok/s) — a quarter of
the QKV win. The difference is entirely the starvation of the folded shapes: QKV lifts the
N=256 k/v rows from **17%** of peak, gate/up start at a healthy **55%**. So weight fusion
pays in proportion to how latency-bound the small-N shapes are — and with the FFN shapes
already ≥53%, fusion is near its ceiling. The corollary is decisive for Tw56: the remaining
~73%-of-decode FFN bandwidth cannot be recovered by fusing. The two fusions are
independent GEMVs and compose with no negative interaction: the full stack (QKV + gate+up)
measures **+5.8%** decode (271.1 vs 256.3 tok/s, `TestCUDAFusionStackSpeedAB`, 5 reps),
slightly super-additive over the +3.7%/+1.1% parts.

### Split-K rejected — the Q4_K decode GEMV is ALU-bound at its ceiling (Tw56, measure-first)

The obvious remaining idea was split-K: give each output row S warps (each summing a
strided subset of the super-blocks) + a shared-mem reduce, for S× the warps-in-flight, to
hide DRAM latency. A prototype (parity-exact vs the one-warp kernel, maxRel 7.6e-5) was
A/B'd on the isolated FFN shapes. It **regressed monotonically** — split-K is strictly
worse at every S:

| shape (K×N) | S=1 (baseline) | S=2 | S=4 | S=8 |
|---|---:|---:|---:|---:|
| 2048×5632 (gate/up) | **196.3** | 156.5 | 149.8 | 117.2 |
| 5632×2048 (down) | **189.5** | 171.7 | 177.1 | 158.2 |
| 2048×2048 (q/o) | **166.4** | — | 136.2 | — |

(GB/s.) More warps-in-flight does not help → these shapes are **not latency-bound, they
are ALU-bound**: the per-block Q4_K scale-decode is the limiter, so extra parallelism only
adds reduction/scheduling overhead. This corroborates Tw44 (which rejected a deinterleaved
layout and judged the residual gap vs Q8 to be scale-decode ALU) with a direct measurement,
and the Tw55(b) gate+up fusion (only +1.1% from ~2× warps at N=5632) said the same. The
probe was discarded (measured & rejected, like Tw44's deinterleave).

**How much ALU headroom? A memory-only floor probe.** To size the win available from cutting
the dequant ALU, a second probe ran the Q4_K GEMV with *every memory load intact* (the 128 B
nibbles, the f16 d/dmin, the packed scales, the activation float4s) but the dequant/multiply
replaced by a trivial accumulation. Its bandwidth is the floor — what the kernel would reach
if the ALU were free:

| shape (K×N) | real GB/s | memory floor GB/s | ALU cost |
|---|---:|---:|---:|
| 2048×5632 (gate/up) | 196.5 | 291.7 | **1.48×** |
| 5632×2048 (down) | 189.3 | 290.8 | 1.54× |
| 2048×2048 (q/o) | 166.7 | 285.1 | **1.71×** |
| 2048×32000 (head) | 219.0 | 329.8 | 1.51× |

The floor is 79-92% of the 360 GB/s peak, so the access pattern is efficient; the real kernel
runs **~1.5× slower purely on dequant ALU**. That headroom is exactly what an **int8/dp4a**
quantized-multiply path targets (llama.cpp's MMVQ quantizes the activation to Q8_1 and does
the nibble·activation products with `__dp4a`, 4 int8 MACs/instruction). ~1.5× is enough to
close/beat llama.cpp-Q4_K_M's ~1.25-1.35× decode lead — so the dp4a rewrite is **warranted**
and booked as **Tw58** (a quality tradeoff: the activation quantization makes it approximate,
validated to a tolerance + a real-model agreement gate, not bit-exact). **Conclusion: the
current f32-multiply Q4_K decode GEMV is at its ceiling, but a dp4a rewrite has a measured
~1.5× to chase — the standing lever to beat the incumbent on decode.** The Tw55(b) fusion
wins stand (they attacked occupancy at the starved small-N k/v shapes, an orthogonal lever).

**Tw58 slice 1 — dp4a is flat, and it tells us *which* ALU dominates.** The natural read of
the ~1.5× floor was "the f32 multiply is the cost → cut it with int8 `__dp4a`" (llama.cpp's
MMVQ). Built exactly that: quantize the activation to int8 per 32-block (Q8_1-style,
validated norm-rel-RMS **5.9e-3** vs the f32 kernel — the int8 activation is numerically
fine) and run the nibble·activation products as `__dp4a` (real DP4A on sm_86, arch checked).
The result was **flat** — dp4a vs f32: gate/up 192.5 vs 196.7, down 183.9 vs 189.4, q/o
149.5 vs 166.8, head 225.5 vs 218.3 GB/s. Going full-f32→dp4a barely moved (196→192) while
stubbing *all* compute jumped to 285, so **the multiply is not the bottleneck — the
per-block scale-decode is** (the f16 d/dmin decode + 6-bit sub-scale/min unpack + the shfl
broadcasts, done once per 32-elem sub-block). This matches Tw44's "residual gap = scale-
decode ALU" and refines the floor probe (its 1.5× headroom is mostly scale-decode, not
multiply). dp4a is discarded as a decode lever; the probe caught it before a multi-fire
integration on a false premise. **The only remaining decode-GEMV idea is to cut the
scale-decode ALU — e.g. store the 8 per-sub-block scales pre-dequantized as f32 (trading
+33% weight bytes for no in-kernel unpack); measure-first, and if flat the Q4_K decode
kernel is definitively at its ceiling and the pivot is prefill (f16/tensor-core, the ~4×
gap) or lower-bit quant.**

**Tw59 — remove the scale-decode ALU directly, and hit the Pareto wall.** If the scale-decode
is the bottleneck, precompute it: re-encode Q4_K into a 192-byte block (128 nibble bytes +
8 f32 `d·sc` + 8 f32 `dmin·m`) so the GEMV *loads* the sub-block scales instead of decoding
them (no f16 decode / 6-bit unpack / shfl). Built it (device re-encode, so it is **bit-exact**
— maxAbs 0 vs the ggml kernel). The kernel's bandwidth leapt to **256-305 GB/s** (vs 197 —
near the 285 memory floor), *confirming* the scale-decode was the ALU limiter. But the +33%
weight bytes (0.75 vs 0.5625 B/w) tax the wall-clock: PDS vs Q4_K µs/op — gate/up 33.7 vs 32.9
(+2.5%), down 36.6 vs 34.0 (+7.5%), q/o 14.9 vs 14.2 (+5%), head **161 vs 170 (−5%)**. Only the
vocab head (biggest, most bandwidth-favorable) wins; the FFN shapes lose — the extra bytes
outweigh the ALU saved. Discarded (measured & rejected).

**Conclusion of the decode-GEMV arc (four convergent probes).** The ggml Q4_K decode GEMV sits
at a genuine **Pareto ceiling**: split-K can't add useful parallelism (not latency-bound); dp4a
can't help (the multiply isn't the cost); the scale-decode *is* the ALU cost, but removing it
costs bandwidth that cancels the gain. Its 144-byte ALU-vs-bytes balance is near-optimal on
GA106. Further decode wins must come from a different axis — lower-bit quant (fewer bytes) or,
far higher-value, the **prefill** path (the ~4× gap to llama.cpp; int8 tensor cores / MMQ).

Repro: `go test -tags cuda -run '^$' -bench BenchmarkGemvQ4K ./backend/cuda/`;
`go test -tags cuda -run 'TestCUDA(QKV|GateUp)Fuse' ./backend/cuda/`.

## CPU serving arc: decode + prefill across all 31 architectures (T762, T777–T793)

The 2026-07-16/17 serving campaign took the per-token CPU decode path and the prompt-processing
path through a measured, value-exact optimization arc. Every change was §V22 A/B-measured on
Apple M2 Pro, and every one preserves outputs exactly (bit-identical or machine-epsilon parity
gates — never a quality trade). Permanent benchmarks live next to each change.

| Change | Measured effect | Parity gate |
| --- | --- | --- |
| Sparse MoE decode (T762): evaluate only the routed top-k experts | 4.0× (8-expert/top-2), 7.8× (64-expert/top-8) per token | < 1e-12 vs dense |
| Tied-head cache (T778): stop re-transposing [vocab, dim] per call (Gemma/Gemma2) | ~221 ms/call eliminated at 32000×2048 | exact |
| `embedRow` (T778): typed row-copy replaces per-element embed loop, 18 decode paths | 14.4 → 1.9 µs/token (7.4×) | exact |
| `rowBuf` KV cache (T779): O(T²) concat-grow → amortized O(T) zero-copy views | 68.6 → 0.47 ms growth loop @ width 2048/T=512 (147×); 1.17× e2e small | exact |
| O(1) recurrent decode (T777/780/781/782): RWKV/Mamba/Mamba-2/Jamba constant-size state | full re-forward per token → constant step | exactly 0.0 |
| Absorbed-MLA latent cache (T783, DeepSeek-V2) | 6.7× less KV memory (≈71× at 236B geometry), 0.85× step time | 6.2e-17 |
| Batched prefill, all 31 architectures (T785–788, 792) | Llama-family 6.7×, MoE 2.2×, Mamba 1.8× prompt processing | bit-identical caches/state |
| Latency-aware CPU pool + GEMV column-split (T793) | 1.68× e2e decode (627 → ~370-400 ms / 500 tokens); pthread share 54% → 8% | bit-exact GEMV; batch/train benches unregressed (train −12%, faster) |

Method notes: targets were found by profiling (`-cpuprofile` on the decode benchmarks), not
guessing — the T793 pool fix came from a profile showing 76% of samples in pool wake/sleep; the
post-fix re-profile confirmed convergence (compute is the top app frame, `madvise` fell 10% → 2.2%).
Two durable correctness lessons from the arc are recorded in the spec: §B64 (dense-vs-sparse MoE
paths differ by ~1 ulp under FMA fusion — bit-parity gates must share the kernel sequence) and
§B65 (race builds contract floating point differently — near-bit parity gates need a race-tagged
tolerance).

The arc was closed by a measure-first op-fusion spike (T800): instrumenting `backend.Execute`
on the decode path showed 66 ops/token with non-kernel dispatch overhead at **2.2% of
wall-clock** (0.18–0.23µs/op), and every fusible elementwise/norm op combined (silu, rope,
rmsnorm, add, mul) at 4.9% of kernel time — matmul (79.4%) and attention (15.6%) dominate.
Extrapolated value of all three candidate fusion families (SiLU⊙Mul, fused residual adds,
norm-into-matmul) is ~1.8% of decode time, below run-to-run bench noise, so elementwise op
fusion was **rejected on measurement** rather than built. The data instead points any future
CPU decode work at the GEMV kernel itself (the `[1,dim]` f64 matmul is ~66% of everything).

### Quantized decode vs float (T819, refreshed 2026-08-22)

`BenchmarkQuantLlamaGenerate500` puts a permanent number on Q8_0 quantized decode over the
same geometry as the float benchmark (dim 256, 4 layers). The original result
was an 8.8× Q8_0 loss before fused ARM64 row-dot kernels. The fresh M2 Pro
campaign uses one Go 1.26.6 binary, `GOMAXPROCS=8`, three generations per
sample, and ten retained process samples after discarding only the first:

| decode, 500 tokens | ns/op |
|---|---|
| float `BenchmarkLlamaGenerate500RowBuf` | 316.2 ms ±7% |
| Q8_0 `BenchmarkQuantLlamaGenerate500` | **251.8 ms ±7% (1.256× faster)** |

Benchstat reports `-20.38%` time (`p=0.002`, n=10) and `-38.69%` bytes/op for
Q8_0. Its allocations/op increase 22.04%, so allocator pressure remains a
separate target, but the historical wall-clock regression is closed. The full
raw set retains a 414.2 ms Q8_0 outlier; no post-warmup sample was removed.

The production-size harness `TestProdCPUQuantDecodeGGUF` then times 64 public
`QuantLlama.DecodeStep` calls on TinyLlama-1.1B Q4_K_M. Model loading, cache
construction, and one process-local warmup are excluded; prior caches remain
live to prevent their collection from contaminating later samples. Seven
retained samples produce a 1.9874 s median (**32.203 tok/s**), exact final-logit
digest `ea3df5516f17df83`, 279,642,384 median allocation bytes, and 296,507
median allocations.

The 2026-08-22 allocation tranche then reuses QuantSwiGLU's private gate
projection for `SiLU(gate) * up` in eager CPU execution. Ten retained
fresh-process A/B medians, after one discarded pair and with order alternated,
move the same 64-step production boundary from **2.211 to 1.982 s**
(`-10.35%`, `p=0.011`), allocated bytes from 266.7 to 199.9 MiB (`-25.04%`),
and allocations from 296.5k to 281.0k (`-5.22%`). Every baseline and candidate
run retains digest `ea3df5516f17df83`. The 5,632-wide leaf middle improves
44.01 to 39.53 us (`-10.18%`, `p=0.000`, n=10), 49,800 to 64 B/op, and 12 to
one allocation/op. Recorded/autograd execution retains explicit `OpSiLU` and
`OpMul`; public inputs and the `up` projection are never mutated. Evidence:
`internal/benchcompare/leadership/evidence/m2-cpu-swiglu-inplace-20260822`;
the reusable analysis opportunity is [perfscan #828](https://github.com/jxsl13/perfscan/issues/828).

The next 2026-08-22 CPU tranche combines the sibling Q4_K gate and up
projections under one row-parallel fan-out while preserving each existing row
dot unchanged. Ten retained alternating fresh-process pairs move the same
64-step production boundary from **2.029 to 1.948 s** (`-3.99%`, `p=0.043`),
allocated bytes from 199.9 to 199.2 MiB (`-0.36%`), and allocations from 281.0k
to 255.7k (`-9.02%`). Every run retains digest `ea3df5516f17df83`. The permanent
Q4_K M1/N4096/K1024 leaf improves 301.3 to 245.5 us (`-18.52%`, `p=0.029`,
n=10), with 42 to 24 allocations/op. Recorded/autograd and unsupported routes
keep independent projections. Evidence:
`internal/benchcompare/leadership/evidence/m2-cpu-q4k-paired-projections-20260822`;
the reusable shared-fan-out opportunity is [perfscan #830](https://github.com/jxsl13/perfscan/issues/830).

The 2026-08-23 producer-consumer tranche then removes the materialized `up`
tensor and applies SwiGLU inside aligned paired-projection chunks. Its ARM64
dual row-dot loads each activation vector once for both Q4_K weights while
preserving both independent accumulation orders. Eight fixed-iteration leaf
pairs move N5632/K2048 projection-plus-SwiGLU from 589.7 to 513.9 us
(**1.148x**) and halve temporary bytes. Five alternating fresh-process pairs
move 64-step production decode from 1.808 to 1.707 s (**1.059x**), with median
allocated bytes down 16.85% and the exact digest retained. Evidence:
`internal/benchcompare/leadership/evidence/m2-cpu-q4k-pair-apply-20260823`;
the general pattern is [perfscan #833](https://github.com/jxsl13/perfscan/issues/833).

Pinned llama.cpp v0.2.0 (`bb4caa754`, build 10566, ggml 0.21.0) runs the same
GGUF, eight threads, CPU-only execution, no KV offload, FlashAttention off,
and 64 generation steps at 88.2–115.2 tok/s across two process medians. This
is deliberately **not** reported as a matched ratio: GoAI's KV cache is f32,
this llama-bench build uses f16 and rejects f32, and their token streams and
starting positions differ. It is an attribution signal that books a matched
shared-dtype harness and whole-step CPU work as the next front, not a
cross-library leadership claim. Full commands, hashes, raw samples, and the
rejected persistent-pool probe are in
`internal/benchcompare/leadership/evidence/m2-cpu-quant-decode-20260822`.

The 2026-08-21 ARM64 Q4_K fused unpack-and-dot kernel closes this mechanism for
the dominant Q4_K single-token projection path. On M2 Pro it reduces Q4_K
M1/N4096/K1024 from 689.5 to 145.9 µs
(4.73×) and a quantized Mamba2 recurrent step from 349.2 to 118.8 µs (2.94×),
with unchanged allocations (`p=0.000`, n=10 after first-sample removal). In
that Q4_K-only campaign Q6_K was the unchanged negative control. See
`internal/benchcompare/leadership/evidence/m2-arm64-q4k-fused-dot-20260821`.

The adjacent ARM64 Q6_K fused unpack-scale-dot kernel then closes the same
scalar bypass for higher-precision K-quant tensors. Its same-binary M2 Pro
campaign moves the K=4096 row dot from 4,815.5 to 452.2 ns (10.65×),
M1/N64/K1024 QMatMul from 76.437 to 7.451 µs (10.26×), and
M1/N4096/K1024 QMatMul from 709.6 to 117.2 µs (6.05×). The quantized Mamba2
recurrent step falls from 364.3 to 101.6 µs (3.59×), while Q4_K remains flat
at 118.9 µs (`p=0.853`). All Q6_K time deltas have `p=0.000`, n=10 after
first-sample removal, and unchanged allocations. The QMatMul benchmark's B/s
field counts logical `M*N*K*4` f32 work and is not a physical memory-bandwidth
claim. This remains an internal ARM64 leadership cell rather than a matched
llama.cpp CPU comparison; the refreshed Q8_0 whole-model cell above is now
faster than float. See
`internal/benchcompare/leadership/evidence/m2-arm64-q6k-fused-dot-20260821`.

Archive revalidation made the shared QMatMul benchmark result observably live
through a typed package sink. Seven process-order-alternated 10,000-iteration
M1/N64/K1024 pairs measured 7,628 ns/op before and 7,634 ns/op after at the
medians (candidate/base 1.00079), with exactly 592 B/op and four allocations on
both sides. The benchmark-integrity change is neutral and does not alter the
Q6_K production claim. The reusable detector opportunity is
[perfscan issue #900](https://github.com/jxsl13/perfscan/issues/900).

## Further reading

- Hoefler & Belli, *Scientific Benchmarking of Parallel Computing Systems* (SC '15) — the canonical treatment of run variance, warm-up and honest reporting that this document's rules follow.
- Georges, Buytaert & Eeckhout, *Statistically Rigorous Java Performance Evaluation* (OOPSLA '07) — why repeated runs with variance beat single numbers, in any language.
- The Go blog, *Profiling Go Programs* and the `testing` package's benchmark docs — the mechanics behind every number here.

## arm64 f32 GEMM fast path (GOEXPERIMENT=simd, ADR-0026)

The `goai-cpu` MatMul numbers above are the DEFAULT build (bit-exact f64 accumulation,
§V10). Building with `GOEXPERIMENT=simd` on darwin/arm64 activates a Plan9-NEON f32-native
GEMM (ADR-0026): MatMul/1024 goes ≈67 → ≈795 GFLOP/s (13×), closing the gap to torch-cpu
from ≈42× to ≈3.3×. The residual is Apple's AMX matrix coprocessor, which torch/numpy reach
through Accelerate but pure-Go NEON cannot — a silicon limit, not a code limit. Run
`GOEXPERIMENT=simd make bench-compare` to see it; the default `make bench-compare` uses the
bit-exact scalar path. (T656.)
 MHA and Conv2D were also routed through this f32-native GEMM (T657): MHA-forward ≈9.9→1.9 ms (torch-cpu gap 13×→2.6×), Conv2D/n8c64hw56 ≈57→281 GFLOP/s (gap 11×→2.2×) — same GOEXPERIMENT=simd gating.

## Apple AMX f32 GEMM (GOEXPERIMENT=simd, darwin/arm64, ADR-0027)

The ADR-0026 residual (≈3.25× vs torch-cpu's 2584 GFLOP/s @1024³) was Apple's AMX matrix
coprocessor, reached two ways (T658, ADR-0027): **Accelerate `cblas_sgemm` via cgo**
(`gemm_accel_darwin.go` + `internal/accel`, needs `CGO_ENABLED=1`) and a **pure-Go raw-AMX
Plan9-asm kernel** (`gemm_amx_arm64.{go,s}`, WORD-encoded AMX ops, M1/M2/M3 only). `gemmF32`
dispatches per shape to the measured winner. Head-to-head medians (M2 Pro, §V22 paired A/B,
GFLOP/s; harness `gemm_amx_bench_test.go`):

| shape | NEON | raw AMX | Accelerate | dispatched winner |
|---|---:|---:|---:|---|
| 256³ | 428 | 537 | 1116 | Accelerate |
| 512³ | 707 | 1524 | 2210 | Accelerate |
| 1024³ | 758 | ≈2100 | ≈2590 | Accelerate (**≈1.0× torch-cpu**) |
| 512×2048×2048 | 656 | **1878** | 1786 | raw AMX (+5%) |
| 2048³ | — | **2325** | 2100 | raw AMX (+11%) |
| 512×2048×4096 | — | **1695** | 1294 | raw AMX (+31%) |
| 512×2048×8192 | 550 | 1570 | 1610 | raw AMX (tie: −3% ≈ thermal noise) |

Dispatch: raw AMX when the B panel `k·n·4 ≥ 16 MiB` and `m ≥ 256` (the >L2 band where
Accelerate falls off), Accelerate otherwise. With `CGO_ENABLED=0` the Accelerate file drops
out and raw AMX serves every m,n ≥ 32 shape — the pure-Go build now reaches ≈2100 GFLOP/s
@1024³ (was 795 NEON-only). MatMul/1024 through the full op path (`GEMM_F32_1024_gflops`):
≈2380 GFLOP/s with cgo, ≈1740 without. Same ADR-0021 tolerance contract as the NEON kernel;
the default (non-simd) build stays bit-exact and untouched. (T658.)

## Measurement note: GPU test-ordering variance ≠ state contamination (2026-07-20)

A GPU-bug fix round (§B78/T868) flagged that running any small metal test *before*
`TestNEFTuneOnTrainedGPT` reproducibly raised its cross-entropy ~0.10 past the 1.3
threshold, and asked whether preceding GPU work degrades a *seeded* run through pooled
buffers handed back unzeroed — which would be a real correctness bug.

Re-measured directly, the contamination reading does not survive its own data. Plain-CE,
NEFTune-trained GPT, n=3 each:

- **NEFTune alone:** 1.309, 1.177, 1.278
- **After a preceding metal test:** 1.214, 1.373, 1.370

The distributions **overlap** — the "alone" max (1.309) exceeds the "after" min (1.214) —
so at n=3 there is no separable effect; both samples are drawn from the same
high-variance ~1.17–1.37 band. The earlier 3/3 "always fails after" observation was a
too-tight threshold sampling the upper tail, not a systematic shift. A seeded run whose
own spread is ~0.20 bits cannot demonstrate a 0.10 mean shift with three samples.

Conclusion: this is test-ordering *variance* against a gate with less margin than the
test's intrinsic noise, not GPU state leaking across tests. The buffer-zeroing hypothesis
is **not supported** by the evidence and is not pursued; the actionable item is the
threshold's margin, and the test is `-short`-skipped so it never runs in CI regardless. If
the buffer-pool question is ever reopened it needs a deterministic probe (same seed, assert
bit-identical output with and without a preceding GPU op), not a noisy end-to-end CE gate.

## ref broadcast: run-length hoist (2026-07-27)

`backend/ref` is the *production* kernel for `OpBroadcast` — neither `backend/cpu`
nor `backend/metal` registers it, so every broadcast on every host lands here
through the `Execute` fallback chain. It is the VJP of every reduction and of
`AddBias`, so it runs once per broadcast-shaped gradient per training step, over
the elements of the larger tensor.

`broadcastKernel` walked a per-element odometer to produce what is, along the
innermost axis, either a verbatim contiguous row (source stride 1) or one value
repeated (stride 0). Hoisting that axis out of the odometer turns each run into a
single `copy` or fill and ticks the odometer once per run instead of once per
element.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkBroadcastF64_256to256x256` | 160,540 ns | 35,730 ns | **4.49×** |

Method: same host (M2 Pro, darwin/arm64, go1.26.5), interleaved A/B over three
rounds with a file-copy toggle of `broadcast.go`, medians reported. An earlier
non-interleaved comparison suggested 5.5×, but the untouched `BenchmarkReshapeF64_64K`
control moved 46.4 → 37.0 µs between those sessions, so the two runs were not
comparable and that figure is discarded — the 4.49× above is the interleaved one.

Bit-identity: the op performs no arithmetic (same-dtype copy), so exact equality
is the bar rather than a tolerance. `TestBroadcastRunsMatchesPerElement` pins the
result element-for-element against the per-element traversal across F32 and F64
for a trailing verbatim row, a trailing broadcast axis, a mixed rank-3 case and a
rank-0 output. The test was proven non-vacuous by mutation: changing the odometer
tick to start at the innermost axis instead of `ndo-2` turns it red.

## gguf Q4_K dequant: bounds-check elimination (2026-07-27)

Q4_K is the dominant modern GGUF weight format, and `dequantQ4_KInto` sits on two
hot chains: once per tensor at load, and once per weight row per matmul per token
through `QMatMul`.

The inner store loop carried one un-eliminated bounds check per output element —
confirmed, not inferred, via `-gcflags=-d=ssa/check_bce/debug=1` reporting
`IsInBounds` at `q4k.go:75:8` and `:76:8`. The cause was open-ended reslicing
(`raw[sb*q4kBlockSize:]`), which leaves the compiler unable to relate the store
index to the slice length. Reslicing to fixed lengths (`raw[o:o+q4kBlockSize]`,
`dst[base:base+64]`) lets it prove the stores in range.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkDequantQ4_K` | 177,736 ns | 154,195 ns | **1.15×** |

Method: same host (M2 Pro, darwin/arm64, go1.26.5), interleaved A/B over three
rounds with a file-copy toggle of `q4k.go`, medians reported.

After the change the per-element `IsInBounds` at `:75`/`:76` are gone; what remains
is one `IsSliceInBounds` per sub-block for the two reslices — N per-element checks
traded for one per-run check, which is the point.

Bit-identity: exact. No arithmetic expression changed — `y[l]` addresses the same
element as `dst[base+l]` by construction — so operand order, accumulation and
rounding are untouched. Golden, round-trip, hostile-input and fuzz suites all pass.
The fixed-length reslices also concentrate the length check at one named site, so a
short `raw` or `dst` now panics there rather than mid-loop.

Not done in this change: the Q6_K half of the same task (its unhoisted per-element
scale products, a larger win at 1.35-1.7x) remains outstanding.

## gguf Q6_K dequant: hoisted scale products (2026-07-27)

The companion to the Q4_K bounds-check fix, and the larger of the two. In a
Q4_K_M mix every `attn_v`/`output` tensor is Q6_K, and `dequantQ6_KInto` sits on
the same two chains: once per tensor at load, once per weight row per matmul per
token through `QMatMul`.

`is := l / 16` took exactly two values across the 32-iteration inner loop, yet the
four scale products `d * float32(int8(sc[sco+is+k]))` were recomputed on every
iteration — 8 distinct values computed 128 times per 128-element group. Splitting
the loop at the `is` boundary hoists them; the block and destination were also
resliced to fixed lengths, as in the Q4_K twin.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkDequantQ6_K` | 230,684 ns | 178,457 ns | **1.29×** |

Method: same host (M2 Pro, darwin/arm64, go1.26.5), interleaved A/B over three
rounds with a file-copy toggle of `q6k.go`, medians reported.

Bit-identity — and here it is a real question, unlike Q4_K, because this change
touches arithmetic grouping. The original expression
`d * float32(int8(sc[...])) * float32(q-32)` associates left-to-right as
`(d*sc)*(q-32)`. Hoisting `s := d*sc` and writing `s*(q-32)` reproduces that
grouping exactly: same operands, same order, same two roundings. Folding the other
way, `d*(sc*(q-32))`, would **not** be equivalent.

That argument was verified rather than trusted: the raw output bits of
`dequantQ6_KInto` were captured for a deterministic 7-block input before and after
the change (7,168 bytes) and compared byte-for-byte — identical. The per-element
`IsInBounds` in the loop body also drops to zero.

## ref reduce-all: fast path off the odometer (2026-07-27)

`backend/ref` is the *production* kernel for every reduction — neither
`backend/cpu` nor `backend/metal` registers `OpSum`/`OpMean`/`OpMax`/`OpMin`/
`OpProd`, so all of them reach `reduceKernel` through the `Execute` fallback
chain. Reductions run per element of the input, in both forward and backward.

For a reduce-all every element lands in `acc[0]`, so the output offset is
invariably 0 and the per-element odometer is pure bookkeeping — with every
effective stride zero it computes `of += 0` once per element. Splitting that case
out and accumulating into a local removes the odometer, the `acc[0]` load/store
and its bounds check from the inner loop.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkSumF64_64K` (reduce-all) | 226,448 ns | 132,089 ns | **1.71×** |
| `BenchmarkSumAxisF64_256x256` (control, unaffected) | 225,401 ns | 225,413 ns | 1.00× |

Method: same host (M2 Pro, darwin/arm64, go1.26.5), interleaved A/B over three
rounds with a file-copy toggle of `reduce.go`, medians reported. The axis-reduce
control takes the untouched branch and does not move, which is what confines the
result to the path actually changed.

Bit-identity: exact, and verified rather than argued — `ref` is the numeric truth
every accelerated kernel is validated against, so a drift here would move the
goalposts for cpu, metal, cuda and vulkan at once. The raw output bits of 5 ops ×
3 axis configurations × 2 dtypes (7,760 bytes) were captured before and after and
compared byte-for-byte: identical. The visit order is unchanged — same ascending
`pos`, same `combine` sequence — so the accumulator sees an identical add chain.

Only the reduce-all sub-step of that work landed. Still outstanding: run-length
strip-mining for the general axis case, devirtualizing the `combine` closure, and
the F32 path's whole-input pre-widening (a 512 KB garbage buffer per call).

## ref reduce, axis case: run-length strip-mining (2026-07-27)

Companion to the reduce-all fast path above, covering the general axis case. The
innermost axis has a constant effective stride across its run, so the run is
either one accumulator fed repeatedly (stride 0, a reduced innermost axis) or a
straight walk down consecutive accumulators (stride 1, the axis survives into the
output). Hoisting it out of the odometer ticks the bookkeeping once per run
instead of once per element.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkSumAxisF64_256x256` | 226,176 ns | 129,071 ns | **1.75×** |
| `BenchmarkSumF64_64K` (control, already hoisted) | 131,981 ns | 132,259 ns | 1.00× |

Method as before: same host, interleaved three-round file-copy toggle, medians.
The reduce-all benchmark serves as the control here — it takes the branch landed
previously and does not move, confining this result to the axis path.

Taken together the two changes put both reduce paths at roughly 1.7× off their
original: reduce-all 226,448 → 132,089, axis 225,401 → 129,071.

Bit-identity: exact, verified over a wider matrix than the first change — 5 ops ×
4 axis configurations × 3 shapes (including a rank-3 and a non-power-of-two) × 2
dtypes, 17,040 bytes, byte-for-byte identical before and after. Every accumulator
still sees the same values in the same ascending order, so its combine chain is
unchanged; only the index bookkeeping around it moved.

Still outstanding from that task: devirtualizing the `combine` closure (gate it on
`-gcflags=-S` showing no `FMADDD` in the reduce core) and the F32 path's
whole-input pre-widening. The 3.5-5× originally predicted covers all four
sub-steps; the two landed here account for ~1.7×.

## nlp StreamingLLM cache eviction: typed row copies (2026-07-27)

`keepSinkRecent` bounds the StreamingLLM KV cache to the first `sinks` rows plus
the last `window` rows. It runs twice per layer per token (K and V), and once the
stream passes `sinks+window` — the steady state that is the entire point of
StreamingLLM — its early return never fires again.

Both retained regions are contiguous row blocks, yet each element went through a
variadic `AtF64`/`SetF64` pair: a stride walk plus an interface dispatch into
storage, per element. Replacing them with two typed copies makes it a memmove.

| Benchmark | before | after | speedup |
| --- | --- | --- | --- |
| `BenchmarkKeepSinkRecent` (2048×2048 → 516×2048, F32) | 6,099,284 ns | 147,826 ns | **41×** |
| throughput | 693 MB/s | 28,595 MB/s | |

Method: same host, interleaved three-round file-copy toggle, medians. The
benchmark is new — none existed, and the package's own streaming tests use
`sinks=2, window=6`, far too small to reach the bound.

This exceeds the 5-8× that was predicted from a per-element-versus-row-copy micro
ratio, and the reason is geometry: at ~1M elements the per-element path also
thrashes cache, while the typed copy is bandwidth-bound. Both arms allocate
4,227,3xx B/op — identical work and identical output size — which is what rules
out the result being an elided-work artifact.

Bit-identity: exact. A same-dtype copy moves the same bits, and the
`SetF64(AtF64(...))` it replaces was already an exact round trip.
`TestKeepSinkRecentMatchesPerElement` pins it element-for-element against the
per-element reference across F32 and F64 and six geometries — past the bound, at
the bound, below it, degenerate widths, no sinks, no window — and is proven
non-vacuous by mutation (swapping the window source offset turns it red).

`copyRows` grew a `copyRowsFrom` sibling that takes a source offset; the original
now delegates to it. It returns false for dtypes it cannot move verbatim, so the
generic per-element fallback is preserved for those.

## M2 Metal per-encoder timestamp profiler (2026-08-17)

The production quantized decoder now has an opt-in attribution path for one
ordinary Metal command buffer. `Decoder.ProfileMetalStep` runs the same recorder
operation sequence as `Step`, but asks Metal for timestamp samples at each custom
compute or blit encoder boundary. The default `NewRecorder` path stays unprofiled.
Callers can use `metal.RecorderProfilingAvailable` to distinguish general Metal
availability from stage-boundary timestamp support before entering this optional
diagnostic path.

The profile is deliberately honest about work it cannot attribute. Metal
Performance Shaders (MPS) owns the internal encoders for dense matrix multiplies,
so those calls increment `OmittedMPS`; a full counter buffer increments
`OmittedOverflow`; rejected or invalid samples increment
`OmittedUnsupported`. The stage-correlation analyzer refuses an incomplete
sidecar rather than silently assigning unattributed time to neighboring kernels.

On the physical M2 Pro, one position-1 TinyLlama-1.1B Q4_K_M decode produced 340
events with zero omissions. Explicit encoder durations covered 7.771 ms of a
9.268 ms command buffer (83.85%), and the first-to-last event span matched the
command interval within one nanosecond. The largest groups were Q4_K matmul at
4.781 ms (61.52%), Q6_K matmul at 1.246 ms (16.04%), decode attention at 0.608 ms
(7.82%), and RMSNorm at 0.513 ms (6.59%). Profiled and ordinary logits were
bit-exact. Absolute durations vary with GPU state; the trace is retained as one
attribution sample, not a stable throughput claim.

The instrumentation is not advertised as a speed improvement. Ten fresh-process,
order-alternating host-only pairs measured the disabled path at 18.70 us/op for
current main and 18.56 us/op with the profiler available (`p=0.739`, unchanged
8 B/op and one allocation). The benchmark covers recorder creation, 32 encoder
constructions, and release without GPU execution, isolating the branch cost that
optional profiling adds.

Two carried fusion candidates were rejected during the same current-main
revalidation. Residual add plus RMSNorm was 0.992x and changed the exact all-logit
digest; Q4_K gate/up plus SwiGLU was exact but 0.985x after disabling the invalid
residual path. The earlier apparent 2.84x result included an obsolete physical-
capacity elementwise dispatch; current main already uses the logical active extent
through `BinaryN`. None of those fusion APIs or kernels is promoted.

The compact raw samples, `benchstat` result, profile output, and reproduction
commands live in
`internal/benchcompare/leadership/evidence/m2-metal-profiler-current-main-20260817`.
For a counter-correlated trace, run:

```sh
TINYLLAMA_GGUF=/absolute/path/to/tinyllama-1.1b-q4km.gguf \
  go run ./internal/benchcompare/metalcounters \
  -package ./internal/benchcompare \
  -benchmark '^BenchmarkProdMetalProfiledDecodeGGUF$' \
  -iterations 1 -buffers-per-iteration 1 -stage-profile \
  -require-exclusive-gpu-window
```

Further reading: Apple, *Counter sampling with Metal* and Xcode GPU profiling;
Go's `benchstat` documentation for repeated-sample comparison. The repository
contract is `PERF-M2-METAL-PROFILER-002`.

## Current M2 production attribution against llama.cpp b10450 (2026-08-17)

The old T887 production row was re-measured rather than carried forward. The
current campaign pins GoAI base
`35de401722eca2ed2e08fc8e4349dae4025bef57`, llama.cpp build 10450 / upstream
`ece963f41b0b02d7a0d61436ae365762c073a4c8`, ggml 0.20.1, and the identical
668,788,096-byte TinyLlama-1.1B Q4_K_M file with SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
Both engines ran on the same Apple M2 Pro at batch one. Five rounds alternated
fresh GoAI and llama.cpp processes; model loading, upload, and one generation
warmup were outside the measured boundary.

The harness correction matters. llama-bench retains only the final logits row
for prompt processing, while the old GoAI comparison used `StepN` and copied
all 64 rows. The current arm uses the already-shipping `StepNLast`. Generation
warms once and then measures context positions 0..63, matching llama-bench's
logical reset after warmup. The test accepts `GOAI_PROD_REPS`; this campaign
sets it to one so every tabulated observation is one fresh-process sample
rather than an unpaired best-of-run.

| Campaign, median of five | GoAI | llama.cpp b10450 | llama.cpp / GoAI |
|---|---:|---:|---:|
| tg64, same Q4_K_M and f32 KV, FA off | 172.0 tok/s | 179.465 tok/s | 1.0434x |
| pp64, same Q4_K_M and f32 KV, FA off | 1,517.9 tok/s | 1,699.017 tok/s | 1.1193x |
| tg64, shipping configs | 172.2 tok/s, f32 KV | 196.792 tok/s, f16 KV/FA auto | 1.1428x |
| pp64, shipping configs | 1,517.9 tok/s, f32 KV | 1,772.679 tok/s, f16 KV/FA auto | 1.1678x |

The f32 arm needed a transparent compatibility repair: b10450 advertises
`-ctk/-ctv` but its local llama-bench parser omits the `f32` spelling. A
three-line parser branch was rebuilt only into `libllama-bench-impl.dylib` and
injected into the original Homebrew executable; the original llama, ggml,
Metal, BLAS, and CPU libraries remained loaded. JSON output gates `type_k=f32`,
`type_v=f32`, build number, and commit. The unmodified shipping arm makes the
configuration difference explicit with `-ctk f16 -ctv f16 -fa auto`.

The result corrects, rather than incrementally improves, the old headline:
current main is 4.34% behind on matched decode, not about 20x behind. The July
MLX number is not promoted into this matrix because it used MLX-native 4-bit
weights, pp56, and an older session. It remains historical context only.

The per-engine GPU profiles bound the next move. GoAI's exact encoder timestamp
sample covered 7.927 ms of a 9.655 ms command buffer with zero omissions and
bit-identical logits. Q4_K plus Q6_K account for 75.90% of attributed duration
and 62.32% of total command time. The external Xcode analyzer joins the pinned
llama-bench process, GPU, command buffers, counters, and shader intervals; it
must skip a final 2.96 us blit to select the preceding compute buffer. In the
retained shipping-config trace, Q4_K/Q6_K are 99.982% of the 2.790 ms sampled
shader duration over a 4.909 ms target shader span.

That external trace also demonstrates the fail-closed boundary. Strict
exclusive-GPU validation rejects it because WindowServer overlaps 417,667 ns
(8.51% of the shader span). The non-exclusive replay retains the overlap in
JSON, so the kernel ranking is usable but absolute cross-engine kernel times
are not claimed. Instruments rejected/stalled the parser-injected f32 launch;
therefore the llama shader distribution is from the original f16-KV/FA-auto
binary, and only the shared K-quant weight-kernel ranking is compared.

This consumes the historical `R-01M01Q0AG0EHN` 7.1x-gap claim. K-quant matvec
is still the largest GoAI family, but a speculative leaf rewrite cannot recover
more than the current 4.34% matched decode deficit. The additional shipping
distance is partly an f16-KV/FlashAttention capability frontier, so it requires
graph/feature attribution before another kernel promotion.

Raw aggregate samples, hashes, the complete parser patch, exact commands, the
GoAI profile, and the compact external shader distribution are committed in
`internal/benchcompare/leadership/evidence/m2-llamacpp-attribution-20260817`.
The repository contract is `M2-INCUMBENT-ATTRIBUTION-HARNESS-001`.

### Opt-in Metal f16 KV cache follow-up (2026-08-18)

The feature-attribution branch promoted `NewQuantF16KV` (now in `nlp/gpu`) at commit
`5ade743b3457370a7b3e40c70ae064696f568d0d`. It stores retained K/V as IEEE
binary16, converts paired K/V projection rows in one Metal dispatch, and reads
the half cache in dk=64 cooperative/split-K attention while retaining f32 Q/O
and accumulation. The established `NewQuant` path and non-Metal backends remain
unchanged.

Three post-commit trained TinyLlama campaigns each ran three interleaved
f32-before/f16/f32-after rounds per context. Every gate passed:

| Context | Full-token f16-KV speedup range | Worst unchanged-f32 spread |
|---:|---:|---:|
| 8 | 1.0270-1.0318x | 1.035x |
| 512 | 1.0310-1.0358x | 1.029x |
| 1024 | 1.0503-1.0634x | 1.036x |
| 1536 | 1.0624-1.0691x | 1.056x |

The representative tokenized prompt retained 76/76 greedy tokens over 64
generated tokens, including a repeated f16 determinism run. Decode logits were
finite with NRMSE 0.000170697 and maximum absolute error 0.00239384. Cache
bytes are exactly halved; exact golden tests cover scalar and paired IEEE
binary16 round-to-nearest-even conversion including an odd tail. Timestamp
labels prove the paired converter and f16 attention execute.

The required five-pair comparison against the same pinned llama.cpp b10450
shipping configuration measured medians of 178.4 versus 195.466625 tok/s at
tg64 and 1,516.2 versus 1,772.392904 tok/s at pp64. The incumbent factors are
now 1.0957x at decode and 1.1690x at prefill. Relative to the preceding GoAI
f32-cache shipping median, decode moves by 1.0360x and prefill remains neutral
at 0.9989x. Because that delta crosses campaigns, the same-process trained-model
A/B above is the primary promotion evidence.

The first implementation used separate K and V conversion dispatches and
missed the ctx512 end-to-end gate at 1.019-1.023x. Pairing both streams in one
alignment-aware `half2` dispatch reduced conversion time from about 143.6 us to
95-108 us and moved every retained ctx512 campaign above 1.03x. The reusable
finding is filed as perfscan issue 764; command-buffer-floor attribution is
tracked in issue 763.

Raw trained-model and incumbent samples, leaf ranges, hashes, exact commands,
and configuration axes are committed in
`internal/benchcompare/leadership/evidence/m2-metal-f16kv-20260818`.

### Resident Metal Top-K sampling and the forward-only boundary (2026-08-18)

The mixed-QKV follow-up refreshes the shipping forward-only medians to 178.5
tok/s tg64 and 1,592.4 tok/s pp64 for GoAI versus 193.311717 and 1,770.109320
for pinned llama.cpp b10450. The incumbent factors are 1.082979× and
1.111598×.

Source inspection found one remaining semantic mismatch in that harness:
llama-bench calls `llama_decode` and `llama_synchronize` but never requests
logits, while GoAI `Step` allocates and copies the full 32,000-float logits
vector. A ten-round alternating attribution measures 178.96 tok/s with that
copy and 179.28 tok/s without it, only 1.00181×. The copy is therefore bounded
as a minor harness charge rather than misreported as the remaining decode
bottleneck.

The charge becomes material only when the complete host fallback also widens
and samples the distribution. On the trained logits, temperature 0.8 + Top-K
40 + Top-P 0.9 costs 459.297 us/token on the host. Metal now implements the
narrow `deviceTopKer` capability by scanning its completed coherent Shared
buffer with a bounded native heap and returning only K pairs. At n=32,000 and
k=56 the leaf measures 62.669-66.691 us/op, 448 B/op, and two O(k) allocations.

Ten alternating trained-model generation pairs preserve the exact 70-token
sequence and improve the full-vocabulary fallback from 153.97 to 163.67 tok/s,
a 1.06301× end-to-end gain. This sampled-generation cell is deliberately not
compared with llama-bench: the incumbent benchmark does not sample. Evidence,
raw samples, model hash, and reproduction commands are under
`internal/benchcompare/leadership/evidence/m2-metal-resident-topk-20260818`.

## GGUF ReadFile mmap path (2026-08-17)

`format/gguf.ReadFile` used to allocate and fill a model-sized encoded data
section before its parallel decoders allocated the final F32 tensors. For a
regular local file, the new path maps the file read-only, parses the header
through the same hostile-input gates, and gives the decoders capacity-clamped
views into the mapped data section. It unmaps only after every decoder has
finished and the returned tensors own independent storage. The portable large-
buffer reader remains the fallback for unsupported platforms, special or empty
files, and mapping failures. A caller must not truncate a mapped file while the
call is active; mutable and streaming sources belong on `Read`.

The primary A/B uses the real 638 MiB TinyLlama-1.1B Q4_K_M checkpoint on an
Apple M2 Pro. Ten fresh benchmark processes alternated whether buffered or mmap
ran first, with one timed full load per arm and a warm page cache:

| `BenchmarkReadFileModelPath` | buffered control | mmap candidate | delta |
|---|---:|---:|---:|
| time/op | 182.00 ms ±13% | **97.12 ms ±8%** | **−46.64%, 1.87x** (`p=0.000`, n=10) |
| heap bytes/op | 4.735 GiB | **4.113 GiB** | **−13.14%**, about 668 MB/op (`p=0.000`) |
| allocs/op | 187.6k | 187.6k | unchanged (`p=0.053`) |

The incumbent comparison uses the existing deterministic 64 MiB F32 GGUF: 16
`[1024,1024]` tensors, values cross-checked in Go, and both sides eagerly copying
all tensor data out of the mapping. Six fresh, order-alternating sessions produced
medians of **3.04 ms for GoAI** and **6.22 ms for gguf-py 0.19.0**, so GoAI is
**2.05x faster** at matched semantics on this cell. The pinned environment is
NumPy 2.5.1, Python 3.14.7, Go 1.26.6, and macOS 26.5.1 (25F80).

Correctness is not inferred from timing: `TestReadFileMappedMatchesBuffered`
compares every metadata value and tensor against the buffered control after the
mapping has been released, and the truncated-section test exercises both parsers.
The package suite, race detector, portable Windows cross-compile, and repository
preflight are release gates. Raw samples, exact commands, and version pins live in
`internal/benchcompare/leadership/evidence/m2-gguf-readfile-mmap-20260817`.

This completes `T-01KYJPSG8XFXVRA5TER8FSAPMH`; the repository contract is
`GGUF-READFILE-MMAP-LIFETIME-001`.

## GGUF mmap-backed quantized open (2026-08-21)

Quantized inference used `ReadRaw(os.File)`, so it avoided the 4.4 GiB eager-F32
expansion but still allocated and filled a 638 MiB encoded-section buffer. The new
`OpenRaw` path exposes the same capacity-clamped `QuantTensor.Data` views directly
from a retained read-only mapping. Its `RawFileHandle.Close` owns the lifetime;
there is deliberately no finalizer because copied tensor views can outlive the
handle. Unsupported platforms and mapping failures retain the buffered `ReadRaw`
fallback.

The Apple M2 Pro A/B uses the real 668,788,096-byte TinyLlama-1.1B Q4_K_M file
(201 tensors; 667,078,656 encoded tensor bytes). Ten fresh processes alternated
arm order, warmed each path outside the timer, used one timed operation, and kept
the page cache warm:

| cell | buffered `ReadRaw` file path | mmap `OpenRaw` | delta |
|---|---:|---:|---:|
| mapped-view open | 78.824 ms ±2% | **8.860 ms ±10%** | **−88.76%, 8.90x** (`p=0.000`, n=10) |
| open + copy every encoded tensor | 113.81 ms ±2% | **72.72 ms ±8%** | **−36.11%, 1.57x** (`p=0.000`, n=10) |
| heap bytes/op, both cells | 652.25 MiB | **15.07 MiB** | **−97.69%**, about 637 MiB/op (`p=0.000`) |

The second cell uses one preallocated consumer buffer and copies all encoded tensor
bytes before closing, so the win survives full payload consumption and is not only
deferred page faults. The open cell measures warm startup/API latency, not physical
disk throughput; its benchmark-derived B/s is not a storage claim.

At matched raw semantics, gguf-py 0.19.0 also maps the same file and exposes its
encoded tensor arrays. Across ten fresh warmed processes its medians are 789.996 ms
for open and 862.237 ms with a full encoded-tensor copy. GoAI's corresponding
medians are 8.8595 and 72.7198 ms: **89.17x** and **11.86x faster**. The incumbent
environment is NumPy 2.5.1 and Python 3.14.7.

Exact mapped/buffered metadata, type, shape and byte parity; capacity clamps;
single-release behavior across handle copies; malformed-input cleanup; package,
race, CGO-disabled and portable cross-compile gates form the correctness boundary.
Raw samples, pins and commands live under
`internal/benchcompare/leadership/evidence/m2-gguf-openraw-mmap-20260821`.
The lifetime contract is `GGUF-RAW-MMAP-LIFETIME-001`; the reusable analyzer
opportunity is tracked as [perfscan issue 798](https://github.com/jxsl13/perfscan/issues/798).

## GGUF ARM64 Q4_K/Q6_K eager dequantization (2026-08-18)

After mmap removed the encoded-section copy, Q4_K and Q6_K expansion remained
the dominant work in eager `ReadFile`: the TinyLlama Q4_K_M fixture contains
514,031,616 encoded Q4_K bytes and 152,678,400 Q6_K bytes. The arm64 path now
uses bit-exact Plan 9 NEON kernels for both formats. Q4_K expands packed nibbles
with table lookup and performs `step*q-offset` without fusion. Q6_K vectorizes
the signed scales and six-bit unpacking while retaining the scalar
`(d*scale)*q` operation order. Other architectures call the unchanged Go
implementations.

Apple M2 Pro, Go 1.26.6, 262,144 output values, ten samples per arm and 300 ms
adaptive windows:

| path | scalar Go | ARM64 NEON | result |
|---|---:|---:|---:|
| Q4_K direct, reusable output | 95.50 µs | **31.68 µs** | **3.01x**, `p=0.000` |
| Q6_K direct, reusable output | 139.42 µs | **24.84 µs** | **5.61x**, `p=0.000` |
| Q4_K public `Dequantize` | 162.13 µs | **80.80 µs** | **2.01x**, `p=0.000` |
| Q6_K public `Dequantize` | 208.79 µs | **72.73 µs** | **2.87x**, `p=0.000` |

Both direct arms remain 0 B/op and 0 allocs/op; the public API retains its
three allocations for the result tensor. Against llama.cpp b10450 pinned to
commit `ece963f41b0b02d7a0d61436ae365762c073a4c8` and built native-ARM CPU-only,
GoAI processes Q4_K encoded bytes at 4.654 versus 1.655 GB/s (**2.81x**) and
Q6_K at 8.658 versus 6.800 GB/s (**1.27x**). This comparison is a matched
dequantization leaf cell and does not imply an inference-wide lead.

The opt-in real-model harness parses once and performs ten scalar/NEON eager
materialization rounds inside one process, reversing order every round and
using fresh destination pages. Medians are 112.632 and 104.846 ms (1.074x).
The result is directionally consistent with a separate fresh-process
`ReadFile` campaign, but the arm spread is above the preferred sub-10% gate;
therefore no statistically significant standalone model-load win is claimed.

A two-pass prototype looked slightly faster in a warm leaf benchmark by using
the output tail as coefficient scratch, yet badly regressed fresh model loads:
it touched about 4.4 GB of newly allocated pages before overwriting them. The
shipping block-local kernel avoids the extra pass. This generalizable
measurement hazard is tracked as perfscan issue 762. Complete samples, hashes,
commands, and rejection evidence live in
`internal/benchcompare/leadership/evidence/m2-gguf-kquant-neon-20260818`.

## GGUF Q4_1 and M2 fused decode-dot (2026-08-22)

Wire type 3 is now exact end to end: 32 weights occupy 20 bytes (`f16 d`,
`f16 m`, and 16 low/high-nibble bytes), and decode uses `q*d+m`. Quantization,
eager and raw GGUF loading, public dequantization, and QMatMul share the same
format implementation. The Apple ARM64 M=1 path performs unpack, affine
dequantization, activation multiply, and row reduction in a single Plan 9 NEON
call; other architectures and M>1 use the portable implementation.

Apple M2 Pro, Go 1.26.6, ten fresh processes per arm, alternating sub-benchmark
order, 300 ms adaptive windows, no discarded samples:

| path | scalar/control | ARM64 NEON | result |
|---|---:|---:|---:|
| row dot, K=4096 | 4,990.5 ns | **826.35 ns** | **6.04x** |
| materialize then dot, K=4096 | 7,611 ns | **826.35 ns** | **9.21x** |
| QMatMul M1/N64/K1024 | 78,553 ns | **13,811 ns** | **5.69x** |
| QMatMul M1/N4096/K1024 | 815,000 ns | **195,197.5 ns** | **4.18x** |

The fused leaf remains 0 B/op and 0 allocs/op. QMatMul allocation counts are
unchanged. Maximum mixed error over 120 arbitrary raw rows was
`6.294893722337496e-16`, below the `2e-5 absolute + 2e-5 relative` gate; the
suite also covers cancellation, known-answer, wire-golden, round-trip,
writer/reader, race, and portable cross-compilation gates.

llama.cpp commit `3af988fabcf79fd81f8720505e684d2aa5bfc786` establishes a
useful but deliberately separated boundary at K=4096. Its Q4_1 x pre-quantized
Q8_1 dot has a 120.595 ns median, 6.85x faster than GoAI's direct-F32 kernel.
Starting from F32 activations, llama.cpp's Q8_1 quantization plus dot has a
1,096.090 ns median, so GoAI's direct-F32 kernel is 1.33x faster. This is not a
matched leadership cell: activation precision, generated inputs, and
accumulation contracts differ. Both numbers are retained to expose conversion
cost and the next CPU microkernel target. Raw samples, pins, source harness,
commands, hashes, and claim limits live under
`internal/benchcompare/leadership/evidence/m2-arm64-q4-1-fused-dot-20260822`.
The generalizable fused affine-nibble opportunity is tracked as
[perfscan issue 819](https://github.com/jxsl13/perfscan/issues/819).

## CPU MoECombine exact output interleaving (2026-08-25)

The production F64/F32 `OpMoECombine` reduction formerly completed one output
column at a time, leaving one loop-carried `FMADD` chain. It now processes four
adjacent columns with independent accumulators while retaining ascending expert
order for every output. This is bit-exact, unlike reduction-axis reassociation;
F32 still widens operands to F64 and narrows only at the final store.

Apple M2 Pro, Go 1.27.0, nine fresh-process fixed-work A/B pairs after one
discarded warm-up pair:

| cell | scalar-output baseline | four-output interleave | result |
|---|---:|---:|---:|
| decode E8 F64, T=1 D=4096 | 27,095 ns | **15,895 ns** | **1.7046x**, 6/9 wins |
| decode E8 F32, T=1 D=4096 | 24,028 ns | **12,965 ns** | **1.8533x**, 7/9 wins |
| prefill E8 F64, T=128 D=2048 | 963,309 ns | **589,262 ns** | **1.6348x**, 8/9 wins |
| prefill E8 F32, T=128 D=2048 | 955,999 ns | **664,469 ns** | **1.4387x**, 9/9 wins |
| high-expert E64 F64, T=32 D=2048 | 3,117,331 ns | **1,932,820 ns** | **1.6128x**, 9/9 wins |
| high-expert E64 F32, T=32 D=2048 | 3,029,996 ns | **1,488,315 ns** | **2.0359x**, 9/9 wins |

All benchmark weights are positive so the timed target always executes the
mixture reduction. The unchanged zero-denominator control moves only 1.0733x.
Allocation counts are identical, and no production allocation site was added.
An eight-column rung stayed exact but repeatedly regressed high-expert F64, so
four is the measured M2 width rather than a universal constant.

Raw pairs, staged-rung measurements, executable hashes, mutation evidence, and
reproduction commands live under
`internal/benchcompare/leadership/evidence/m2-cpu-moecombine-interleave-20260825`.
The generalizable detector lesson is tracked as
[perfscan issue #906](https://github.com/jxsl13/perfscan/issues/906); the
random-input branch-bypass benchmark defect is
[perfscan issue #907](https://github.com/jxsl13/perfscan/issues/907).

## Tensor pool release-token recycling (2026-08-25)

Putting a slice value into `sync.Pool` boxes its three-word header. The raw
`Allocator` API cannot avoid that cost because it exposes only a slice, but a
`Storage` object owns the whole acquire-to-release lifetime. Pooled F32/F64
storage now carries a pointer token allocated only with a cold backing buffer
and returns that same pointer on release. The existing size-class `sync.Pool`
still controls GC reclamation and accepts public slices, so cross-path reuse and
the exported API remain exact.

Apple M2 Pro, Go 1.27.0. An external public-API harness alternated exact main
`1823fccf2ab22dd173df3ea19550d3179eb48099` and candidate fresh processes after
one discarded warmup pair:

| serial cell | exact main | release token | result |
|---|---:|---:|---:|
| F32, 64 elements | 277.1 ns | **213.2 ns** | **1.300x**, 7/9 wins |
| F32, 65,536 elements | 2,985 ns | **2,899 ns** | **1.030x**, 4/9 wins |
| F64, 64 elements | 335.9 ns | **285.3 ns** | **1.177x**, 6/9 wins |
| F64, 65,536 elements | 8,169 ns | **7,893 ns** | **1.035x**, 4/9 wins |

| parallel cell | exact main | release token | result |
|---|---:|---:|---:|
| F32, 64 elements | 183.8 ns | **177.8 ns** | **1.034x**, 5/7 wins |
| F32, 65,536 elements | 1,411 ns | **1,375 ns** | **1.026x**, 6/7 wins |
| F64, 64 elements | 220.8 ns | **170.1 ns** | **1.298x**, 5/7 wins |
| F64, 65,536 elements | 2,402 ns | **2,319 ns** | **1.036x**, 3/7 wins |

All warm production cells drop from three to two allocations; the small cells
drop from 248 to 224 B/op. Isolated F32/F64 token cycles are 0 B/op and 0
allocs/op. The unchanged public raw allocator remains neutral and retains its
API-bound 24 B/op allocation. A private freelist was rejected because it would
retain large buffers across garbage collections; creating a fresh pointer
wrapper per release was rejected because it only moves the allocation.

Raw pairs, harness source, exact scope, and correctness gates live under
`internal/benchcompare/leadership/evidence/m2-tensor-pool-release-token-20260825`.
The reusable ownership-token pattern is reported as
[perfscan issue #908](https://github.com/jxsl13/perfscan/issues/908).

## Go 1.27 compatibility rebuild (2026-08-25)

GoAI now declares Go 1.27.0 as its module floor and runs every CI lane with Go
1.27.x. To separate the compatibility decision from compiler performance,
identical current-main source at `8e81197759faa8b8660ffab9f989d1edd2a8e6ea`
was compiled into frozen Go 1.26.6 and Go 1.27.0 binaries. Nine alternating
pairs ran on Apple M2 Pro, macOS 26.5.1; warmups were excluded.

| benchmark | GOMAXPROCS | Go 1.26.6 | Go 1.27.0 | result | 1.27 wins |
|---|---:|---:|---:|---:|---:|
| SVD 128x128 | 12 | 30.748157 ms | 29.306284 ms | **1.049x faster** | 9/9 |
| Eigh VJP 128 | 1 | 4.097625 ms | 4.060631 ms | 1.009x faster | 6/9 |
| MoECombine backward | 1 | 19.207853 ms | 18.176724 ms | **1.057x faster** | 6/9 |
| Eigh VJP 128 | 12 | 2.934442 ms | 2.645581 ms | 1.109x faster | 5/9 |
| MoECombine backward | 12 | 7.731329 ms | 8.245376 ms | **1.066x slower** | 2/9 |

The parallel host was variable. SVD's 9/9 direction is robust, but parallel
Eigh's 5/9 direction is not a standalone speedup claim. The opposing parallel
MoE result is retained instead of hidden: a compiler upgrade is not uniformly
positive, and future MoE scheduling work must treat Go 1.27 as its incumbent.

Raw pairs and reproduction commands live under
`internal/benchcompare/leadership/evidence/go127-toolchain-rebuild-20260825`.
The generalizable requirement to fingerprint and cross-check the compiler is
[perfscan issue #912](https://github.com/jxsl13/perfscan/issues/912).

## Go 1.27 ARM64 F32 Abs dispatch crossover (2026-08-25)

The Go 1.27 ARM64 F32 Abs leaf clears sign bits in a four-register NEON stream.
Its previous `1<<18` fan-out threshold predated that narrower kernel. The M2 Pro
route now remains serial below `1<<21` values and parallel from that boundary.

Nine fresh-process pairs alternated policy/process order at `GOMAXPROCS=12`.
The policy benchmark preallocates input and output; the production benchmark
also includes tensor allocation and backend dispatch.

| values | selected policy | policy direction | complete-operation result |
|---:|---:|---:|---:|
| 262,144 | serial | **1.361x**, 9/9 serial wins | allocation-heavy result noisy |
| 349,440 | serial | **1.192x**, 9/9 serial wins | 354,955 → **344,511 ns**, 8/9 wins |
| 524,288 | serial | **1.075x paired**, 7/9 serial wins | 1.034x paired, 5/9 wins |
| 1,048,576 | serial | **1.108x paired**, 7/9 serial wins | 1.019x paired, 6/9 wins |
| 2,097,152 | parallel | 1.021x paired, 7/9 parallel wins | **1.092x paired**, 8/9 vs serial |

The allocation-heavy cells vary as GC and host pressure move, so weak 5/9 and
6/9 directions are not promoted to standalone throughput claims. The boundary
is instead supported by both the stable preallocated policy crossover and the
8/9 production rejection of an over-serializing `1<<22` candidate. Serial
production cells remove the parallel closure/barrier pair, dropping from six
to four allocations. Raw-bit tests cover `threshold-1`, `threshold`, in-place
execution, tails, infinities, signed zero, and signaling/quiet NaN payloads.

Raw pairs, the complete `1<<18` through `1<<23` exploratory sweep, frozen
binary hashes, and reproduction commands live under
`internal/benchcompare/leadership/evidence/m2-go127-abs-f32-crossover-20260825`.
The reusable requirement to invalidate measured crossovers after leaf,
scheduler, or toolchain changes is
[perfscan issue #914](https://github.com/jxsl13/perfscan/issues/914).
