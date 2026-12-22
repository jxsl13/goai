# backend/cpu perf notes (last-percentile sweep, 2026-07)

Techniques researched and applied during the §V22-measured optimization pass of
`backend/cpu/`, with the A/B numbers observed on the darwin/arm64 (M-series,
GOMAXPROCS=12) host, `CGO_ENABLED=0`. Every change kept the documented parity
class (bit-identical where claimed, ulps otherwise); no tolerance was relaxed.

## 1. Bounds-check elimination via hoisted row subslices + `range`

The single biggest lever of the pass. The typed attention/norm/softmax cores
indexed 2-D data as `x[base+d]` inside `for d := 0; d < dk; d++` loops: every
access pays a bounds check plus full address arithmetic, and the generic
(`[T float32|float64]`) instantiations made it worse. Rewriting each inner loop
to hoist a three-index subslice per row and drive the loop with `range`

```go
qr := q[qBase : qBase+dk : qBase+dk]
kr := k[kBase : kBase+dk : kBase+dk]
for d, qv := range qr {
	s += float64(qv) * float64(kr[d])
}
```

lets the compiler prove the range index in-bounds (range-loop accesses on the
ranged slice are check-free) and shrinks the addressing to a single induction
variable. The three-index form also pins `cap`, which helps the prove pass and
prevents accidental aliasing growth.

Measured (median of interleaved A/B, `-count≥4`):

| kernel | shape | before | after |
|---|---|---|---|
| `mhaBwd` | 512×512, 8h causal f32 | 53.0 ms | 21.6 ms (−59%) |
| `mhaFwd` (incl. §2) | same | 17.4 ms | 14.2 ms (−18%) |
| `flashAttnTyped` (incl. §2) | 512×512 8h blk64 | 27.4 ms | 13.4 ms (−51%) |
| `retentionBwd` | 512×64 | 6.24 ms | 5.39 ms (−14%) |
| `softmaxTyped` | 2048² f32 | 6.3 ms | 5.6 ms (−8%) |

Counter-example: the same rewrite on the norm *forwards* (rmsNormFwd /
layerNormFwd) measured flat — those loops are memory-bandwidth bound, so the
saved checks hide behind loads. Reverted per §C3. BCE only pays where the loop
is issue-limited, not bandwidth-limited.

Sources: [Go 101 — BCE](https://go101.org/optimizations/5-bce.html),
[Bounds checking in Go](https://unskilled.blog/posts/bounds-checking-in-go/),
[Ardan Labs — BCE in Go](https://www.ardanlabs.com/blog/2018/04/bounds-check-elimination-in-go.html).

## 2. Loop-interchange to contiguous streams, division hoisting

`mhaFwd`/`flashAttnTyped`/`retentionFwd` accumulated the output with `d` outer /
`j` (keys) inner, reading `v[j*kvDM+kvOff+d]` — a stride-`kvDM` walk per output
element, and `mhaFwd` recomputed `row[j]/sum` for every `d` (sk·dk divisions).
Swapping to `j` outer / `d` inner with a small f64 accumulator buffer keeps each
output element's ascending-`j` summation order (bit-identical values — division
is deterministic, computing `row[j]/sum` once yields the same float) while
making `v` reads contiguous and collapsing the divisions to one per key.
Measured alone on `mhaFwd`: 21.2 → 16.5 ms (−22%); `retentionFwd` 3.2 → 1.88 ms
(−40%); `flashAttn` 27.4 → 22.8 ms (−17%) before the §1 rewrite stacked on top.

The same reassociation-free trick tiles the norm backwards' dγ/dβ column
reductions: keep each column's ascending-row order but walk the matrix row-major
in per-worker column bands (`layerNormBwd` 818 → 623 µs, `rmsNormBwd` 809 →
540 µs on 512×1024 f32).

## 3. FP contraction (FMA) is context-dependent — pin it at parity edges

The Go spec allows the compiler to fuse `x*y + z` into one rounded FMA "possibly
across statements", and gc's choice is context-dependent: during this pass, the
norm-backward dγ accumulation flipped between fused and unfused when *unrelated
code elsewhere in the package changed*, moving the result a few ulps and
tripping the 1e-15-relative parity test against `backend/ref` (whose own
contraction also shifts as it is edited). Two spec-guaranteed pins exist:

- `acc += float64(u * x)` — an explicit conversion **forces rounding**, i.e.
  plain mul-then-add, never fused;
- `acc = math.FMA(u, x, acc)` — always fused (single rounding; compiles to a
  native FMADD on arm64, no call).

Both are deterministic regardless of what the optimizer does around them.
`norm.go` now fences the tiled dγ/dβ accumulations with the conversion form,
matching ref's devirtualized core (which rounds `g·x̂` through a scratch slice
before accumulating). Cost: not measurable vs the unfenced loop on the norm
benches. Lesson for this package: any reduction that must satisfy an
ulps-tolerance against another compilation unit should pin its contraction
explicitly rather than trust the default.

Sources: [go#17895 — spec: allow FMA](https://github.com/golang/go/issues/17895)
(explicit casts force rounding; parentheses do not),
[go#25819 — math: add guaranteed FMA](https://github.com/golang/go/issues/25819),
[FMA & FP consistency](https://siboehm.com/articles/23/Inlining-FMA-FP-consistency).

## 4. Fork/join barriers dominate medium ops — fuse row-parallel passes

Profiling `conv2d` (581 µs/op) showed ~75% of samples in
`pthread_cond_wait`/`_signal`/`findRunnable`: the kernel ran im2col, GEMM and
the output scatter as three sequential `parallelWork` barriers, and the pool
workers parked/rewoke between each. All three stages operate on the same
disjoint row bands, so they fuse into ONE pass per band (fill rows → GEMM band →
scatter band): identical per-row operations, bit-identical output, two fewer
fork/joins, and the band's im2col rows are still cache-hot for the GEMM.
Measured: conv2d fwd 588 → 480 µs (−18%); conv2d bwd (fill+dXcols fused, and
col2im+dX-store fused per image) 1376 → 1299 µs (−6%).

## 5. Kill transposes: transposed-A GEMM band

conv2d-backward materialized `colsᵀ` (k×rows, all strided writes — 12% of the
kernel's flat profile) just to feed `dW = colsᵀ·dO` to the row-major band GEMM.
`gemmATF64Band` reads A as stored `[K,M]` (`A[p*m+i]`) with the same 4-row
register blocking and the same ascending-p per-element accumulation —
bit-identical to transpose-then-multiply, zero transpose traffic, and the
4-element `A[p*m+i:i+4]` reads are contiguous. Part of the 1557 → 1299 µs
(−17% total) conv2d-backward win.

## 6. Devirtualize hot unary kernels — but only where the call was the cost

`unOp(f)` calls its `func(float64) float64` per element (indirect call).
Direct-call kernels measured: Exp −10%, Tanh −5%, Log −3% (64K f64). A sigmoid
twin was built, measured **flat**, and reverted — sigmoid's cost is the
`math.Exp` + divide, not the dispatch. Devirtualization pays only when the
callee is cheap relative to an indirect call.

## 7. Misc measured wins

- `pool2dMax`: compare natively in `T` instead of converting every tap to f64
  (f32→f64 is exact and monotonic → same winner, same stored bits; NaN
  never wins under strict `>` in both forms). With the `isMax` branch hoisted
  out of the pixel loop and window rows subsliced: MaxPool −3%, AvgPool −8%
  (8×16×64×64, k2 s2 f32).
- `addBiasKernel`: each row is a same-length vector add → route through
  `internal/simd.AddF64/F32` (BCE'd tight loop here, archsimd AVX on
  amd64+GOEXPERIMENT=simd for free). −4–5% on 512×1024 f32, bit-identical.
- conv2d-backward dBias: one row-major pass with `f` accumulators instead of
  `f` stride-`f` column sweeps (ascending-r order per filter preserved →
  bit-identical). ~1% of the backward kernel — marginal but strictly less
  memory traffic on every shape.

## Not touched, deliberately

- `gemm.go`/`gemm_nosimd.go` band kernels: BLIS-style blocking was already
  built, measured and discarded on this host (§T74/§B28 note in gemm.go);
  the remaining headroom is wider FMA SIMD, host-blocked on arm64 (§T11b).
- `binOp`/`broadcastContig`: elementwise binaries are memory-bound through the
  simd primitives already; the Add/Mul benches are dominated by tensor
  allocation, not the loop.
- `parThreshold`/pool dispatch internals: retuning the crossover or chunk
  count reproduced current behavior at the measured break-even; the fused-pass
  work (§4) attacks the same overhead with better returns.

## Where the allocation actually goes (T1168, measured)

A byte-per-op sweep of the largest cells puts almost all of it in ONE place,
and it is not a leak, a missing pool or a churn pattern — it is the op API.

    BenchmarkMTAForward_ch16   283 ms   500 MB/op    4942 allocs
    BenchmarkCoPE_512x256_h4    25 ms   179 MB/op     808 allocs

Allocation profiles of both:

- MTA: **85.6% is `tensor.heapAllocator.allocF32` reached through
  `tensor.NewOn`** — the output tensor every kernel constructs for its result.
- CoPE: **99.6% is `allocF64`, 78.5% of it under `backend.Execute`** — the
  same thing, with almost nothing else in the profile.

At ≈101 KB per allocation on MTA and ≈221 KB on CoPE, these are whole
intermediate tensors, one per op in the graph.

### Three things this is NOT, each ruled out by measurement

- **Not GC clearing the scratch pool.** `sync.Pool` is emptied every GC cycle,
  which would make a pooled buffer allocate on nearly every get under this
  much pressure. Raising GOGC from 100 to 1600 moved MTA only 498 → 461 MB/op
  (−7.5%) and did not improve the clock, so at most a fourteenth of the
  allocation is GC-induced pool loss.
- **Not a leaking or thrashing scratch pool.** Instrumented over an
  MHA/Conv/MatMul benchmark set, `getF64` recorded 105 gets against 105 puts —
  balanced, so nothing leaks — with 12 misses of which only 2 were a buffer
  being GROWN; the other 10 were first-time creation per P. An 88% hit rate
  with balanced puts is a pool working as designed, and its bytes in a profile
  are the one-time fill of the per-worker working set.
- **Not per-job gather churn.** That pattern is real and was fixed where it
  occurs (T1167, forest gather, −38.4% bytes), but it does not appear here.

### Why it stays deferred

Kernels RETURN their output tensor to the caller, so recycling one needs
ownership and lifetime semantics the op API does not have: nothing tells a
kernel whether its result is a graph temporary that dies at the next op or a
value the caller keeps. An arena with explicit release, or a tensor whose
buffer is checked back in by the executor once its consumers have run, is the
shape of the fix; a pool cannot be bolted on underneath the current contract.

Recorded so the next allocation sweep does not re-derive it: on this tree the
allocation axis for `nn` and `backend/cpu` ends at the op API, and the pooling
opportunities BELOW it are already taken.

## The WKV recurrence: `math.Max` in the innermost position (T1181)

WKV's numerically-stable scan takes a running maximum twice per token per
channel — the innermost position there is. Moving those onto `internal/fmath`
(see `perf-notes-ref.md` for why the builtins are not a drop-in) measured:

| Benchmark | before | after | delta |
|---|---|---|---|
| `nn.BenchmarkWKV` | 17.71 ms | 15.28 ms | **−13.7%** |
| `cpu.BenchmarkWKVF32_512x1024` | 3.273 ms | 2.688 ms | **−17.9%** |
| `cpu.BenchmarkWKV_512x1024` (F64) | 3.275 ms | 3.211 ms | −2.0% |

The −13.7% lands almost exactly on `math.archMax`'s 13.1% share of the `nn.WKV`
profile.

### The F64 arm was flat because the call is in another package (corrected T1182)

T1181 recorded this as "the F64 path dispatches into SIMD assembly, so there is
nothing left to convert." That explanation was wrong. `simd.WKVScanRangeF64` is
**portable Go** outside the AVX build — `internal/simd/wkv_scalar.go` — and it
carries two `math.Max` calls per token per channel. The F64 arm was flat because
the sweep never opened that file, not because the work had left Go.

Converting it (T1182) moved the arm the earlier round could not:

| Benchmark | before | after | delta |
|---|---|---|---|
| `cpu.BenchmarkWKV_512x1024` (F64) | 3.234 ms | 2.863 ms | **−11.5%** |
| `cpu.BenchmarkWKVF32Ref_512x1024` | 3.190 ms | 2.632 ms | **−17.5%** |
| `autograd.BenchmarkWKVBackward_256x1024` | 3.039 ms | 2.750 ms | **−9.5%** |

The generalizable form: a kernel file's own call sites are not the kernel's call
sites. Follow the dispatch into helper packages before concluding an arm has
nothing left — and confirm the routing rather than assuming it. Mutating the max
in `internal/simd/wkv_scalar.go` reddens exactly the two CPU-F64 digests below
and neither Ref case, which is what proves where that path lands.

### Rejected: the SVM solver

`classic/svm.go` has eight of these calls in its working-set loops. Converted,
`BenchmarkSVCFit/n4000_rbf` measured 6.11 → 6.27 ms — slightly **worse** — and
`SVCPredict` was flat at 600 µs. Its profile is dominated by
`pthread_cond_wait`/`signal`: the fit is parallel and the scalar loop is not
what it is waiting on. Reverted.

### Unmeasured, and kept anyway

`nlp/rwkv_decode.go` and `nn/rwkv_block.go` carry the same recurrence in
single-token decode form. There is no decode benchmark in the tree, so these two
are converted on the strength of the measured twin rather than on their own
number. The arithmetic is identical and `fmath` is bit-identical to `math`, so
the only open question was speed, which the twin answers.

### What the gate proves, and what it does not

`nn/wkv_minmax_bitidentity_test.go` freezes five digests, two of them with
`+Inf`, `-Inf` and `NaN` planted in the same channel. Those hostile cases do
**not** distinguish `math.Max` from the raw builtin here: WKV carries the
running maximum forward, so the one pairing the two disagree on turns the
channel's state to `NaN` either way within the same step. A raw-builtin mutation
of all six sites leaves every digest unchanged.

The equivalence therefore rests on `internal/fmath`'s own exhaustive pair test.
These digests catch a **mis-edit** — substituting `Min` for `Max` at one site
reddens three of the five cases — and the infinities keep the branch-skipping
equality tests around the max exercised rather than only its ordinary path.

## MoBA's block-selection set: a map in the innermost loop (T1185)

Mixture-of-Block-Attention picks the top-K past blocks per query and attends only
to those. The membership test lived in a `map[int]bool` **built fresh for every
query and probed once per key**, which put `runtime.mapaccess1_fast64` at 5.4% of
the profile on top of an allocation per query. The gate slice was rebuilt per
query too.

The keys are block indices, dense in `[0, nBlocks)`. A slice is the natural
container, and a **generation counter** makes the per-query reset free: bump the
counter, write it at the selected indices, and test equality instead of
membership — no clear proportional to `nBlocks`.

| Measure | before | after | delta |
|---|---|---|---|
| `BenchmarkMoBAAttention` | 10.96 ms | 9.94 ms | **−9.3%** |
| bytes/op | 2.967 MB | 2.464 MB | **−16.9%** |
| allocs/op | 20533 | 10301 | **−49.8%** |

### The `len` trap

The selection loop was bounded on `len(selected)`, which a slice does not have.
An explicit counter is only equivalent when the inserted keys are **distinct** —
here they are, because the gate loop visits each past block exactly once, so
every insert is new and counting inserts reproduces the map's length. That has to
be read off the key source, not assumed.

### The gate is a digest, not a tolerance

A membership set that differs by one element changes *which* keys get scored, and
every resulting number stays entirely plausible. Four shapes are frozen: a
sequence that is not a multiple of the block size (so the last block is short),
a `topK` above the block count (every past block selected), a block-aligned
shape, and `topK=1` (only the current block ever in the set).

### Not converted

The generic `AtF64` fallback arm carries the same map. It is the slow path taken
only by dtypes the flat-`float64` fast path cannot expose, and `PS3083` still
reports it — correctly.

### The P·V accumulation, jammed (T1186)

The same kernel's output row does not vary with the attended key, so the
accumulation loaded and stored the whole row once per key for a single
multiply-add each. Eight keys per pass hold `orow[d]` in a register across eight
of them.

| Benchmark | before | after | delta |
|---|---|---|---|
| `BenchmarkMoBAAttention` | 9.92 ms | 7.49 ms | **-24.5%** |

Widths 6 and 8 tie (7.45 vs 7.44 ms); width 2 leaves half the win (8.35). Every
width from 2 to 8 leaves the digests unchanged, which is what says the
association is right — the accumulator is an explicit local, not a compound
assignment over the sum of eight products.

**The obvious alternative is both slower and wrong.** Most attended keys sit
outside the top-K blocks, so their score is `-Inf`, their softmax weight is
exactly `+0`, and the whole inner loop adds nothing. Skipping them with a
per-key branch measured **8.46 ms against the jam's 7.44** — worse. It would not
be equivalent either: `0` times an infinite or NaN value is `NaN`, not zero, so a
`v` holding a non-finite entry would get a different answer. No digest over
ordinary data can see that, which is the reason to state it rather than to test
for it.

Still reported by `PS3075`: the per-block key-sum at `moba.go:84`. It is
`O(seq·dk)` per head against this loop's `O(seq^2·dk)` and was not measured.

## RetNet's recurrent decode, and a limit on "bit-identical" (T1189)

`RetentionRecurrent` carries a `[dk,dv]` state across steps. Two loops over the
key dimension dominate it: the state update `S[i,j] = gamma*S[i,j] + k_i*v_j`
(35% of the profile) and the output dot `out[j] += q_i*S[i,j]` (40%).

Only the second one shipped.

| Benchmark | before | after | delta |
|---|---|---|---|
| `BenchmarkRetentionRecurrent_256x256` | 21.52 ms | 16.51 ms | **-23.3%** |
| `BenchmarkRetentionRecurrent_512x128` | 14.23 ms | 11.22 ms | **-21.1%** |
| `BenchmarkRetentionRecurrent_256x64` | 1.540 ms | 1.124 ms | **-27.0%** |

### Count the multiplies before promising bit identity

The state update looks like the easier of the two — every `S[i,j]` is written
once from its own old value, so the keys are genuinely independent and grouping
them changes no arithmetic at the source level. Jamming it moved the output.

It moved **even at `dk=1`**, where the jammed body never executes and the
surviving tail is textually identical to the code that was already there. The
whole-function FMA count went from 192 to 196.

The cause is the expression shape. `gamma*S + k*v` **adds two products**, so two
fused-multiply-add contractions are legal — fuse either multiply into the add —
and they round differently. Which one the compiler picks is not stable across
restructuring the enclosing function. The output dot's `out[j] + q_i*S[i,j]` has
**one** multiply and therefore one legal contraction, which is why it jams
cleanly.

So the rule is not about the loop at all: an accumulation is safely jammable when
its expression holds a single multiply. With two, "the arithmetic is unchanged"
is a statement about the source that the compiler is free to contradict.

This is also the clearest case yet for freezing bits rather than comparing to a
tolerance. A one-ulp drift in a recurrence compounds across steps, and no
gradient check or accuracy assertion would have said a word.

## Mamba-2's SSD scan, and the two-product rule confirmed (T1190)

`SSDRecurrent` has the same two-loop shape as RetNet: a state update
`h[i,j] = a_t*h[i,j] + b_i*x_j` and an output dot `y[j] += c_i*h[i,j]`, at 43%
and 38% of the profile.

The state update was jammed first, deliberately, to test T1189's finding on a
second kernel. **All five digests moved**, exactly as RetNet's did. The output
dot, one product, jammed cleanly.

| Benchmark | before | after | delta |
|---|---|---|---|
| `BenchmarkSSDRecurrent_256d256n128` | 11.33 ms | 8.96 ms | **-20.9%** |
| `BenchmarkSSDRecurrent_512d128n64` | 5.988 ms | 4.471 ms | **-25.3%** |
| `BenchmarkSSDRecurrent_256d64n16` | 0.459 ms | 0.459 ms | flat (control) |

The flat cell is a control by construction: at `n*d = 1024` the kernel takes its
strided output path instead of the interleaved one, and that path is untouched.

### PS3084

The hazard is now a check: an in-place update inside a nested loop whose
right-hand side adds two products and reads the destination back, where the
destination varies with the outer loop and some factor does not. **101 sites**,
overwhelmingly optimizer update rules of the form
`m[i] = beta*m[i] + (1-beta)*g[i]` — a population worth knowing about, since
optimizer element loops are a standing perf target here.

It is a warning, not a candidate list: the advice is that jamming these is a
one-ulp change and must be described as one, and that the neighbor loop adding a
single product is usually the better target anyway.

Four conditions, each pinned by a fixture that reddens when it alone is removed.
Two of those fixtures had to be rewritten before they isolated anything: a `+=`
form is rejected by the operator test and a bare `h = a*h` by the add test, so
neither ever reached the product count that a mutation was weakening.

## Gated linear attention: the third kernel with this pair (T1191)

GLA carries a `[dk,dv]` state and has the now-familiar two loops — a state update
`S = S*g_i + k_i*v` and an output dot `o[j] += q_i*S[i,j]`. Only the second was
touched, on the rule established in T1189 and confirmed in T1190.

| Benchmark | before | after | delta |
|---|---|---|---|
| `BenchmarkGLA_512x128` | 13.27 ms | 9.99 ms | **-24.7%** |
| `BenchmarkGLA_256x64` | 1.242 ms | 0.908 ms | **-26.9%** |

No new rule this round: `PS3075` found the jammable loop and `PS3084` marks the
one beside it as off limits, which is exactly the division those two checks
exist to draw. Four recurrent kernels now follow it — RetNet, Mamba-2 SSD, GLA
and MLA.

### Not taken

`Mamba2Forward_512` is the largest benchmark in this area at 177 ms and was
profiled first. It is **72.8% `gemmF64Band`** — the CPU GEMM — so the leverage
there is in a kernel with a known BLAS-shaped ceiling, not in a loop this
technique reaches. Left alone deliberately rather than for lack of size.

## Cache the quotient, not its reciprocal (T-01M0V52YFDFSF)

The typed MoE-combine backward repeated `weight[i]/denominator` in every hidden
output dot and then performed the same division again for the expert gradient.
Both operands are invariant across the hidden dimension, so the exact rounded
quotient can be stored once per token and expert. This is different from the
usual reciprocal-strength reduction: `weight[i] * (1/denominator)` moved F64
bits and is explicitly rejected by the mutation gate.

The memory schedule still matters after removing the divisions. Six alternating
candidate pairs compared two bit-identical schedules:

| dtype | retained schedule | rejected schedule | measured reason |
|---|---|---|---|
| F64 | four adjacent output accumulators | one row-major output pass per expert | register tile median 1.113x faster, 4/6 wins |
| F32 | one row-major output pass per expert | four-output tile | widening makes row streaming 1.035x faster at the medians |

The final T4096/E8/D256 production cell used nine alternating frozen-binary
pairs on Apple M2 Pro with `GOMAXPROCS=12`:

| benchmark | before median | after median | speedup | paired wins |
|---|---:|---:|---:|---:|
| `BenchmarkMoECombineBackward` F64 | 13.416355 ms | 10.386168 ms | **1.292x** | 8/9 |
| `BenchmarkMoECombineBackwardF32` | 11.755059 ms | 10.988136 ms | **1.070x** | 7/9 |

The host was under variable concurrent load, so the alternating pair direction
and win counts are part of the claim; the absolute times are not a cross-library
leadership result. Median allocation counts remain 64 for F64 and 60 for F32.
Extending each worker's scratch from D to D+E crosses a size class and adds about
3.1 KiB/op, less than 0.005% of the output-dominated 64/32 MiB totals.

The generalized detector request is perfscan issue #909. `PS1010` found the two
expert-column walks and disappeared after scheduling, but no existing check
identified the dominant invariant division. The requested rule is deliberately
exact: compute the original division once and reuse its result; never recommend
reciprocal multiplication when output bits are a contract.

## Four-output reuse in Eigh backward (T-01M0V7KKKCES5)

The eigendecomposition VJP forms `tmp = inner*Vᵀ` with one output row owned by
each parallel callback. The original scalar column loop reloaded the same
`inner[a,b]` value for every output column. Computing four adjacent columns
together keeps four independent accumulators, shares that source-row load, and
retains the exact ascending `b` reduction order. A scalar tail handles every
`n%4` remainder without padding or a second layout.

Eight balanced alternating frozen-binary pairs on Apple M2 Pro used
`GOMAXPROCS=12` and a 750 ms benchmark time:

| shape | before median | after median | speedup | paired wins |
|---|---:|---:|---:|---:|
| n=128 | 3.532182 ms | 3.024644 ms | **1.168x** | 6/8 |
| n=256 | 21.236037 ms | 17.336679 ms | **1.225x** | 8/8 |

The host was variable enough that absolute timings are not a leadership claim;
the balanced process order, paired directions, and win counts are the evidence.
Allocations remain 228/op at n=128 and 356/op at n=256.

The Float64-bit oracle now covers n=5, 6, 7, 12, 48, and 64, spanning all four
tail remainders and both serial and parallel thresholds. Reversing the reduction
order fails immediately at n=5, proving that the gate protects the exact
arithmetic schedule. Focused external perfscan no longer reports the PS6010
site after transformation. The production-shaped validation is perfscan issue
#911.

## Register-tile depthwise causal Conv1D channels (T-01M0VJKX5ZEYN)

The Mamba/Jamba CPU Conv1D kernel used one channel accumulator and walked the
activation input with a `D`-element stride through its short tap loop. Four
adjacent channels now keep four independent F64 accumulators, so each tap reads
a contiguous four-value activation band. Every output still reduces taps in
ascending order and narrows once, retaining Float64-bit identity for F32 and
F64, bias/no-bias, causal prefixes, and odd channel tails.

Nine alternating frozen-binary Apple M2 Pro pairs at `L2048,D1024,K4` give the
conservative production result:

| dtype | before median | after median | speedup | paired median | wins |
|---|---:|---:|---:|---:|---:|
| F32 | 2.517768 ms | 1.460454 ms | **1.724x** | **1.630x** | 9/9 |
| F64 | 1.534858 ms | 1.066286 ms | **1.439x** | **1.517x** | 9/9 |

Allocation counts remain six per operation. Single-P boundary controls win 9/9
at `L1,D1024,K4`, 9/9 at unaligned no-bias `L64,D1023,K4`, and 7/9 at
`L512,D256,K8`; their paired medians are 1.258x, 1.933x, and 1.488x.

A full contiguous-row interchange was rejected because exact F32 semantics
required per-worker F64 scratch and increased allocation pressure. An
eight-channel tile was also rejected after splitting only 5/9 against four
channels for each dtype. The host was variable, so paired directions constrain
the claim and the absolute times are not cross-library leadership evidence.
The reusable PS1006/PS4008 lesson is [perfscan issue #915](https://github.com/jxsl13/perfscan/issues/915).

## Inline exact reduction Min/Max combines (T-01M0VMYCBAEZN)

Go 1.27 still implements `math.Max` and `math.Min` as out-of-line assembly
calls on Apple ARM64. CPU reduce-all and trailing-axis kernels paid that call
for every element despite already using four independent accumulators. The new
helpers retain the dominant-infinity behavior, signed-zero result, and NaN
payload bits while lowering the common path to inline language `max`/`min`
built-ins. ARM64 uses the operand order selected by its assembly implementation;
other architectures delegate uncommon NaN inputs to their own math routine.

Nine alternating frozen-binary Apple M2 Pro pairs with Go 1.27.0 give:

| benchmark | before median | after median | speedup | paired median | wins |
|---|---:|---:|---:|---:|---:|
| reduce-all Max F64, 256K | 1.393048 ms | 274.035 us | **5.083x** | **4.957x** | 9/9 |
| trailing-axis Max F64, 4096x4096 | 23.571097 ms | 6.069971 ms | **3.883x** | **4.158x** | 9/9 |
| trailing-axis Min F64, 4096x4096 | 27.269331 ms | 7.545648 ms | **3.614x** | **4.187x** | 9/9 |
| leading-axis Max F64, 4096x4096 | 31.081155 ms | 27.870283 ms | **1.115x** | **1.090x** | 7/9 |

Allocations remain four per reduce-all operation and eight per trailing-axis
reduction; the leading route has no structural allocation change.
Cartesian raw-bit tests cover both signed zeros, infinities, three NaN payloads,
and every operand order; the same oracle passes natively on ARM64 and under
Rosetta AMD64. A bare built-in was rejected because it changes NaN paired with
the dominant infinity and selects different payload bits. The host was variable,
so paired directions constrain these local kernel claims; they are not a
cross-library leadership result. Compiler diagnostics confirm an inline cost of
24 and every reduce-all/trailing hot-loop call is inlined. Focused external
perfscan drops from 20 PS3082 findings to zero. The reusable detector request is
[perfscan issue #916](https://github.com/jxsl13/perfscan/issues/916).

## Shared F64 NEON logistic leaf (T-01M0VQEJ6GEY3)

The Apple ARM64 `GOEXPERIMENT=simd` route now shares one two-lane, degree-13
FMA exponential pipeline between SiLU and sigmoid. A mode selected once per
call changes only the final numerator: SiLU multiplies by the input, while
sigmoid preserves the stable positive/negative split and repairs NaN payloads
with an ordered vector select. The global ARM64 `vexpF64Fast` capability remains
false, so tanh, softplus, soft-cap, GELU, and unrelated composites are not
promoted by this change.

Nine alternating frozen-binary Apple M2 Pro pairs with Go 1.27.0 give:

| benchmark | before median | after median | speedup | paired median | wins |
|---|---:|---:|---:|---:|---:|
| Sigmoid F64, 64K | 658.926 us | 217.549 us | **3.029x** | **3.029x** | 9/9 |
| SiLU backward F64, 256K | 1.310995 ms | 628.120 us | **2.087x** | **2.195x** | 9/9 |
| existing SiLU F64 leaf, 256K | 691.117 us | 696.405 us | 0.992x | 1.043x | 6/9 |

Sigmoid and SiLU-backward allocation counts remain six and seven. The original
SiLU leaf control is neutral within run noise: its independent medians differ
by 0.76%, while the paired median favors the shared implementation and six of
nine pairs win. Dense sigmoid validation observes maximum relative error
2.220e-16 over 262,145 values; vector bodies and scalar tails are bit-identical,
including signed zeros, infinities, and NaN payloads. Native ARM64 plain/SIMD
and race tests, Linux ARM64/AMD64 cross-builds, and Rosetta AMD64 SIMD tests
cover the capability partitions. Objdump confirms D2 FMA, divide, compare, and
select instructions in the shared leaf.

Focused external perfscan v1.81.0 drops from six PS6077 findings to five. The
general shared-transcendental-leaf result is
[perfscan issue #917](https://github.com/jxsl13/perfscan/issues/917). These are
local same-machine kernel claims, not cross-library leadership evidence.

## Reused F64 NEON logistic derivative (T-01M0VTHS92F97)

Apple ARM64 `GOEXPERIMENT=simd` Softplus backward now writes the validated
two-lane NEON sigmoid directly into the final gradient buffer, then streams the
upstream gradient once for an in-place multiply. This removes the scalar
`math.Exp` loop without adding scratch or extending the assembly ABI. The global
ARM64 `vexpF64Fast` capability remains false, and Softplus forward, tanh,
soft-cap, GELU, WKV, SSM, default builds, and AMD64 behavior are unchanged.

Nine alternating frozen-binary Apple M2 Pro pairs with Go 1.27.0 give:

| benchmark | before median | after median | speedup | paired median | wins |
|---|---:|---:|---:|---:|---:|
| Softplus backward F64, 256K | 710.607 us | 264.545 us | **2.686x** | **2.468x** | 9/9 |

The operation remains at seven allocations. A same-binary direct control puts
the scalar gradient loop at 1.906083 ms and the shared logistic leaf plus
multiply at 558.779 us (**3.411x**). Dense validation observes maximum relative
error 3.370e-16 over 262,145 values; vector bodies and scalar tails produce the
same bits as `g*sigmoidF64poly(x)`, including signed zeros, infinities, and NaNs.
Native ARM64 plain/SIMD and focused race gates, Linux ARM64/AMD64 cross-builds,
and a focused Rosetta AMD64 SIMD regression gate pass. The two failures from a
full Rosetta suite reproduce identically in untouched-main and candidate WKV
and tanh tests, outside this ARM64-only source partition.

Focused external perfscan v1.81.0 drops from five PS6077 findings to four. The
general derivative-consumer result is recorded on
[perfscan issue #917](https://github.com/jxsl13/perfscan/issues/917). These are
local same-machine kernel claims, not cross-library leadership evidence.

## Composed F64 NEON tanh (T-01M0VW5BZ2FR1)

Apple ARM64 `GOEXPERIMENT=simd` tanh now composes
`tanh(x)=2*sigmoid(2*x)-1` from the shared two-lane F64 logistic leaf. The
output buffer first receives `2*x`, becomes the sigmoid result in place, and is
then transformed to `2*y-1`; no scratch allocation or assembly ABI extension
is required. Explicit zero-sign repair retains `tanh(-0)`. A dedicated
`vtanhF64Fast` capability enables only this validated composite, leaving global
`vexpF64Fast`, other deferred F64 operations, plain builds, and AMD64 unchanged.

Nine alternating frozen-binary Apple M2 Pro pairs with Go 1.27.0 give:

| benchmark | before median | after median | speedup | paired median | wins |
|---|---:|---:|---:|---:|---:|
| Tanh F64, 64K | 322.985 us | 132.859 us | **2.431x** | **2.449x** | 9/9 |

Allocation counts remain six per production operation. A same-binary direct
control puts the scalar polynomial twin at 518.047 us and the composed NEON
leaf at 159.562 us (**3.247x**). Dense validation observes maximum absolute
error 3.331e-16 over 262,145 values; vector bodies and scalar tails produce the
same bits as the scalar polynomial twin, including signed zeros, infinities,
NaNs, and an unmodified input. Native scalar and SIMD suites cover the parallel
production route; focused race, Linux ARM64/AMD64 cross-build, and Rosetta AMD64
SIMD gates also pass. The broad SIMD gate exposed a stale bit-exact parallel
tanh assertion: the test now applies the existing tight approximate contract
only when the binary records `GOEXPERIMENT=simd`, while the plain build retains
its exact reference assertion. The sole full Rosetta failure is the known WKV
bit-identity baseline failure and is unrelated to this ARM64 source partition.

Focused external perfscan v1.81.0 drops from four PS6077 findings to three. The
general shared-transcendental-composition result is recorded on
[perfscan issue #917](https://github.com/jxsl13/perfscan/issues/917). These are
local same-machine kernel claims, not cross-library leadership evidence.

## Single-pass F64 NEON soft-cap (T-01M0W06V0GEVT)

The rejected three-pass ARM64 composition around the shared logistic leaf was
fast in isolation but lost its advantage once two extra streaming transforms
met the already-parallel scalar `math.Tanh` baseline. The replacement is a
dedicated two-lane assembly boundary that performs `x/cap`, the degree-13
exponential reduction for `exp(-2*abs(x/cap))`, the tanh quotient, sign repair,
and `*cap` between one input load and one output store. It has its own
`vsoftcapF64Fast` capability, leaving global F64 exp policy and the established
sigmoid, SiLU, tanh, Softplus, and non-ARM64 routes unchanged.

Implementation commit `ae26df41` was compiled into frozen baseline and
candidate binaries that differ only in the ARM64 soft-cap capability flag.
Both use Go 1.27.0 on Apple M2 Pro, macOS 26.5.1, `GOMAXPROCS=12`, a 750 ms
benchmark time, one excluded warmup, and alternating process order. The host
was variable, so the predeclared gate uses per-pair ratios and win counts:

| pair | order | 64K baseline | 64K candidate | 256K baseline | 256K candidate |
|---:|:---:|---:|---:|---:|---:|
| 1 | B→C | 158.287 us | 162.497 us | 311.524 us | 357.442 us |
| 2 | C→B | 152.532 us | 125.724 us | 322.667 us | 249.463 us |
| 3 | B→C | 165.318 us | 148.926 us | 376.461 us | 327.997 us |
| 4 | C→B | 177.045 us | 138.007 us | 502.242 us | 317.159 us |
| 5 | B→C | 176.058 us | 175.038 us | 392.235 us | 363.193 us |
| 6 | C→B | 182.866 us | 167.517 us | 413.898 us | 383.560 us |
| 7 | B→C | 174.995 us | 145.240 us | 377.146 us | 338.624 us |
| 8 | C→B | 223.502 us | 173.387 us | 734.044 us | 399.418 us |
| 9 | B→C | 215.801 us | 254.122 us | 903.357 us | 472.379 us |

| production shape | baseline median | candidate median | independent | paired median | wins |
|---|---:|---:|---:|---:|---:|
| F64 64K, cap 30 | 176.058 us | 162.497 us | **1.083x** | **1.110x** | 7/9 |
| F64 256K, cap 30 | 392.235 us | 357.442 us | **1.097x** | **1.148x** | 8/9 |

Both production cells retain eight allocations per operation. In a same-binary
serial leaf control, 64K moves from 584.489 to 159.763 us (**3.658x** by
independent medians, **3.602x** paired, 5/5 wins), and 256K moves from 2.330479
ms to 640.754 us (**3.637x**, **3.552x** paired, 5/5). This separates the
kernel gain from the smaller complete-operation gain after parallel scheduling
and output allocation.

The unchanged sigmoid production control is 1.033x by paired median with 3/5
wins. The unchanged SiLU leaf is 0.996x by paired median with 1/5 wins and zero
allocations on both sides; its normalized instruction stream is unchanged and
the 0.45% direction is host noise, not a regression claim. Objdump confirms
the new soft-cap loop contains vector divide, FMA reduction, quotient, sign
bit operations, ordered NaN select, and one load/store traversal.

Dense cap-30/cap-50 validation observes maximum absolute errors of 8.438e-15
and 1.288e-14 over 262,145 values. Vector bodies and scalar tails are
bit-identical, including aliasing, signed zeros, infinities, and exact quiet-NaN
payloads. Native plain/SIMD tests and Linux ARM64, Linux AMD64 SIMD, and Windows
AMD64 SIMD test-binary builds pass. The general lesson—when a vector leaf loses
after materializing affine pre/post passes, fuse the complete algebraic
consumer into the leaf—is recorded on
[perfscan issue #917](https://github.com/jxsl13/perfscan/issues/917). Focused
external perfscan v1.81.0 drops from three PS6077 findings to two, leaving
ARM64 F64 Softplus forward and GELU as the remaining cross-partition gaps.
These are local same-machine kernel claims, not cross-library leadership
evidence.

## Single-pass F64 NEON Softplus (T-01M0W39FV0F7Z)

Apple ARM64 `GOEXPERIMENT=simd` Softplus now keeps the complete stable formula
`max(x,0)+log1p(exp(-abs(x)))` between one input load and one output store. The
two-lane assembly kernel interleaves two independent vectors through the
degree-13 F64 exponential reduction, then replaces the coefficient registers
with the Cephes double-log rational for `1+exp(-abs(x))`. An ordered select
restores quiet-NaN payloads. A dedicated `vsoftplusF64Fast` capability leaves
global `vexpF64Fast`, GELU, existing sigmoid/SiLU/tanh/soft-cap routes, plain
builds, and non-ARM64 behavior unchanged.

The frozen baseline uses main `5e70abfd`; the candidate implementation is
`022ea11e`. Both use Go 1.27.0 on Apple M2 Pro, `GOMAXPROCS=12`, a calibrated
500 ms Go benchmark sample per row, and alternating fresh-process order:

| pair | order | 64K baseline | 64K candidate | 256K baseline | 256K candidate |
|---:|:---:|---:|---:|---:|---:|
| 1 | B→C | 702.493 us | 183.477 us | 1.253059 ms | 358.002 us |
| 2 | C→B | 687.549 us | 180.317 us | 1.219804 ms | 350.822 us |
| 3 | B→C | 691.697 us | 184.850 us | 1.253975 ms | 352.023 us |
| 4 | C→B | 693.599 us | 183.965 us | 1.225069 ms | 351.272 us |
| 5 | B→C | 698.468 us | 180.112 us | 1.224096 ms | 347.584 us |
| 6 | C→B | 690.980 us | 180.782 us | 1.233982 ms | 351.153 us |
| 7 | B→C | 697.205 us | 182.244 us | 1.225204 ms | 349.235 us |
| 8 | C→B | 693.911 us | 180.403 us | 1.227647 ms | 348.347 us |
| 9 | B→C | 697.278 us | 190.670 us | 1.225262 ms | 363.392 us |

| production shape | baseline median | candidate median | independent | paired median | wins |
|---|---:|---:|---:|---:|---:|
| F64 64K | 693.911 us | 182.244 us | **3.808x** | **3.822x** | 9/9 |
| F64 256K | 1.225262 ms | 351.153 us | **3.489x** | **3.508x** | 9/9 |

Both production cells retain six allocations. Same-binary serial leaf medians
move from 544.983 to 261.380 us at 64K (**2.085x**) and from 2.223694 to
1.047816 ms at 256K (**2.122x**), with zero allocations. The unchanged
sigmoid and soft-cap production controls move against the candidate by paired
medians of 0.973x and 0.960x respectively, so host drift makes the target gains
conservative rather than explaining them; their allocation counts and source
paths are unchanged.

Dense validation over 262,145 values spanning [-800,800] observes maximum
absolute error 7.105e-15. Vector bodies and scalar tails are bit-identical;
aliasing, input immutability, signed zeros, infinities, and two quiet-NaN
payloads pass. Objdump confirms one load/store traversal with D2 FMA, divide,
fold, and ordered-select instructions. Native plain and SIMD suites, focused
race tests, Linux ARM64/AMD64 and Windows AMD64 SIMD test-binary builds, and
`make preflight-full` pass. Focused external perfscan v1.81.0 reduces PS6077
from two findings to one, leaving ARM64 F64 GELU. The generalized register-
resident composite lesson is recorded on
[perfscan issue #917](https://github.com/jxsl13/perfscan/issues/917#issuecomment-5408382260).
These are local same-machine kernel claims, not cross-library leadership
evidence.

## Short K-quant prefill on M2

The default exact and SIMD F32 AMX paths accept eligible Q4_K and Q6_K
prompts starting at 16 rows. Both paths pad incomplete activation tiles,
and the exact path preserves ordered F64 accumulation.

## Half-precision AMX operands for K-quant prefill on M2

Build with `GOEXPERIMENT=simd go build -tags amxhalf` to enable this path in
the CPU SIMD backend. Eligible Q4_K and Q6_K projections round activations
and dequantized weights to F16 before multiplying in AMX with F32
accumulation. Packing weights directly from the quantized blocks avoids an
intermediate F32 panel.

The path uses 32-row and 32-column tiles and supports up to 16,384 input
features. It accepts prompts with at least 16 rows and pads incomplete
activation tiles. It requires a multiple of 32 output columns and at least
128 columns. It uses fewer rows per
chunk for wide projections to keep packed activation scratch within 8 MiB.
Inputs that do not fit those tiles, or results containing NaN or infinity, use the existing F32 or exact path. The default build and direct
`gguf.QMatMul` calls retain their existing arithmetic.

## Qwen3.5 decode working storage

CPUQ8K reuses separate projection storage for attention, DeltaNet, and mixer output. Generation also reuses its vocabulary projection buffer. `DecodeStep` still returns independent logits for callers that retain a row. Each prompt chunk computes rotary angles once per position and reuses them across attention heads and layers. Generation exits after emitting its final requested token.

On an M2 Pro with Go 1.27.5, `BenchmarkQwen35CPUWorkingStorage` used four synthetic Q4_K layers with a 32,000-token vocabulary and generated 32 tokens from a six-token prompt. Allocated bytes per generation fell from 6,076,968 to 1,769,592. Both builds generated identical token IDs, and the rotary reference test verifies exact float32 results. The serving sweep was active during this allocation check. Full-checkpoint throughput and the latest llama.cpp CPU comparison remain tracked in [#1797](https://github.com/jxsl13/goai/issues/1797).

## Fused short CPU prefill batches

The Darwin arm64 CPUQ8K worker team now fuses gate, up, SiLU, activation quantization and down for 2–32 rows. Gate and up intermediates stay in per-worker scratch, and the down projection reads the packed hidden rows. An unpaired last row uses the same quantized activation layout as single-token decode. A rejected activation still falls back to one-token arithmetic.

On an M2 Pro with eight threads, `BenchmarkSwiGLUStrictPrefillStorage` reduced allocated bytes for a 32-row fixture from 629,192 to 94,235. The fixture verifies bitwise parity with separate projections and checks the first and last rows against one-token execution. A 32-row batch through the first feed-forward layer of Qwen3.5-9B Q4_K_M matched all 131,072 reference values bit for bit. Reproduce the checkpoint test with `GOAI_TEST_QWEN35_CPU_GGUF=/path/to/model.gguf go test ./backend/cpuq8k -run '^TestQwen35CheckpointSwiGLUPrefill$' -count=1`.

### Qwen3.5 parallel CPU convolution

The recurrent convolution computes disjoint channels in parallel while
retaining token order within a channel and tap order within each output.
The checkpoint test checks the result, final window and first-row
checkpoint exactly against serial convolution.

On an M2 Pro with Go 1.27.5 and eight CPU workers, a same-process timing
test alternated the convolution settings over the same loaded
Qwen3.5-9B Q4_K_M checkpoint. Median 64-token decode rose from 15.97 to
16.23 output tok/s. Median 128-token prefill including the first prediction
rose from 39.32 to 42.21 input tok/s. A separate four-pair comparison
against the previous tree measured 15.32 to 16.26 decode tok/s and
35.59 to 40.73 prefill tok/s. The exact-logit and first-token checks
matched the reference.

In the CPU-only comparison, llama.cpp b13269 `467be7e23` reached a median
21.07 decode tok/s at eight threads with GPU devices disabled. The
remaining decode gap is tracked in [#1797](https://github.com/jxsl13/goai/issues/1797).

### Qwen3.5 CPU baseline with llama.cpp b13304

On an M2 Pro (32 GB), Go 1.27.5, and the published Qwen3.5-9B Q4_K_M
checkpoint, four alternating CPU-only runs yielded these median rates.

| Workers | GoAI decode (tok/s) | llama.cpp decode (tok/s) |
| ---: | ---: | ---: |
| 6 | 15.45 | 18.76 |
| 8 | 16.09 | 21.13 |

GoAI measured 64 DecodeStep calls after warming up the model. The llama.cpp
b13304 build (2dbf557c4) used `llama-bench -ngl 0 -dev none -p 128 -n 64`.
GoAI's batched pp128 through the first generated token measured 51.55 input
tok/s at eight workers; llama-bench's prefill-only case measured 99.35 input
tok/s. The eight-worker decode rate remains below the issue's 90% target.

In an instrumented eight-worker replay, feed-forward sublayers accounted
for about 40% of wall time, and exact Q5_K projections inside the DeltaNet
mixer accounted for about 29%. Splitting the ARM64 dot-product accumulator
chains, software prefetching, reusing bounded workers for fallback
projections, and building with Go profile-guided optimization did not
produce a repeatable decode gain. Allowing ten or twelve native workers
instead of eight dropped the median from 16.29 to 13.84 or 13.57 tok/s
in a separate paired test. All 64 reference logit rows had the same
SHA-256 digest under each configuration.

### Fused affine for exact ARM64 Q5_K decode

Single-row resident Q5_K projections combine the affine weight calculation
into one fused multiply-add when the GGUF half scales are finite. The half
scale, group scale and code produce a product representable in float32, so
the change retains the original weight bits and accumulation order.

On an M2 Pro with eight workers, six paired 64-token runs in the same loaded
Qwen3.5-9B Q4_K_M process measured a 3.95% median paired throughput gain.
Separate-process timings varied substantially. The full 64-row logit
hashes and the hashes of the first prediction after 128-token prefill
matched the original kernels on both the 9B and 2B checkpoints.

### Qwen3.5 final-layer prefill work

Every prompt row still supplies keys and values to the final attention
layer. Earlier prompt tiles need only those cache updates. In the final
tile, the last row alone feeds the query and output projections and, for
a dense final layer, the feed-forward sublayer.

On an M2 Pro with eight workers, five same-process pairs of Qwen3.5-9B
Q4_K_M pp128 measured a 1.48% median paired gain. Separate-process medians
were 51.95 and 52.71 input tok/s through the first generated token. The
2B timing varied between the two measurement methods. Eight generated
logit rows after prefill and all 64 standalone decode logit rows matched
bit for bit on both checkpoints.

### Precomputed additive bias for resident Q5_K

Resident Q5_K stores the additive affine bias when it packs each weight block.
Decode can pass it directly to the fused multiply-add. Each packed block
occupies 336 bytes.

On the M2 Pro, six paired 64-token runs in one loaded Qwen3.5-9B Q4_K_M
process measured a 4.10% median paired gain at eight workers. Separate-process
medians were 16.81 and 17.06 decode tok/s. All 64 decode logit rows and the
first prediction after 128-token prefill matched bit for bit on the 9B and
2B checkpoints.

### Ordered ARM64 Qwen3.5 attention

The ARM64 score kernel assigns four independent key rows to SIMD lanes.
Each lane accumulates features in the scalar float32 order. The value
kernel keeps adjacent output channels in registers and accumulates the
normalized weights in token order.

The M2 Pro used eight CPU workers, Go 1.27.5, and the Qwen3.5-9B Q4_K_M
checkpoint. Decode used four alternating pairs of 64 steps after a shared
2,048-token prefix in one loaded model. Prefill used three interleaved
runs per implementation and timed through the first generated token.
The llama.cpp b13304 runs used `-dev none -ngl 0`.

| Workload | Scalar GoAI tok/s | Ordered ARM64 GoAI tok/s | llama.cpp tok/s |
| --- | ---: | ---: | ---: |
| Decode after 2,048 cached tokens | 13.71 | 15.53 | 19.88 |
| Prefill 512 tokens | 46.05 | 48.24 | 94.67 |

The median paired decode gain was 13.2%. The isolated 4,096-key score
kernel fell from 926 to 310 microseconds and value accumulation from 442
to 164 microseconds. The separate-process short-decode timings varied
substantially. All 64 logit rows and the first prediction after prefill
matched the scalar path bit for bit on the 9B and 2B checkpoints.

### Paired resident Q5_K projections in CPU prefill

On the M2 Pro, resident Q5_K prompt tiles with at least 16 rows share
activation loads across two adjacent output columns. The kernel evaluates
eight feature streams at a time and retains the original float32
reduction tree and float64 block accumulation. Smaller prompt tiles
use the single-column kernel.

On an M2 Pro with eight workers and Go 1.27.5, the warm crossover toggled
the paired kernel in one loaded model and counted each eligible
projection. The 128-token runs used five alternating pairs per model.
The 512-token run used three pairs. Times include the first prediction.

| Checkpoint and prompt | Original input tok/s | Paired input tok/s | Median paired gain | llama.cpp b13304 input tok/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B, 128 tokens | 53.65 | 57.82 | 7.7% | 99.02 |
| Qwen3.5-2B, 128 tokens | 195.62 | 211.67 | 8.6% | 424.61 |
| Qwen3.5-9B, 512 tokens | 52.62 | 53.35 | 4.7% | 91.96 |

The native 32-row projection with 4,096 inputs and 512 outputs took
3.12 ms with one output column at a time and 2.72 ms with paired columns.
The warm runs produced identical first-prediction logit hashes.
Independent 64-step decode runs also matched every logit row. The 9B
decode medians were 17.18 tok/s before and 17.17 tok/s after, versus
20.48 tok/s for llama.cpp on the CPU-only run.

### Paired ARM64 Qwen3.5 DeltaNet state tiles

The ARM64 recurrence shares each key and query broadcast across two
eight-channel state tiles. Prediction reads the state. Update repeats
the same rounded decay multiply before writing the new state, preserving
the float32 accumulation order and the packed state layout.

The M2 Pro used eight CPU workers, Go 1.27.5, and the same Qwen3.5-9B
Q4_K_M checkpoint. The recurrence probe rotated across 32 resident heads.
The decode column uses the warm 64-step crossover. Prefill at 512 tokens
uses three interleaved independent runs through the first generated token.

| Workload | Original | Paired tiles | llama.cpp b13304 |
| --- | ---: | ---: | ---: |
| 128-wide recurrence per head | 4.41 µs | 2.50 µs | — |
| Decode | 17.31 tok/s | 17.52 tok/s | 21.10 tok/s |
| Prefill 512 tokens | 53.05 input tok/s | 57.24 input tok/s | 95.02 input tok/s |

The warm 64-step crossover had a 1.8% median paired decode gain.
A shorter 18-round crossover measured a 0.53% median paired decode
gain for two tiles and a 0.13% loss for four tiles. Four tiles ran
faster in the isolated recurrence probe. Checkpoint timings varied across
runs. All checked decode logits and prefill predictions on both the 9B
and 2B checkpoints matched bit for bit.

### Native ARM64 Qwen3.5 convolution and gate

The macOS ARM64 CPU path now evaluates four depthwise convolution
channels together and applies the DeltaNet output gate in vectors.
Convolution updates the same taps in order with the ARM64 reference
FMAs. The activation rounds the sigmoid to float32 before multiplying.
Its exponential is shared with the existing native feed-forward SiLU.

The M2 Pro used eight CPU workers, Go 1.27.5, and Qwen3.5 Q4_K_M.
Same-process decode used eight rounds of 24 steps per arm. Prompt
processing used four rounds at 128 tokens through the first prediction.
Each round rotated through scalar, convolution-only, gate-only and
combined arms. The table gives the median paired change from scalar.
The 2B decode runs varied considerably across rounds.

| Checkpoint | Workload | Convolution | Gate | Combined |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | Decode | 1.36% | 0.27% | 1.79% |
| Qwen3.5-9B | Prefill 128 | 2.48% | 1.15% | 2.99% |
| Qwen3.5-2B | Decode | 11.50% | 2.62% | 5.46% |
| Qwen3.5-2B | Prefill 128 | 4.89% | 1.32% | 5.32% |

The separate-process medians were interleaved with the official
llama.cpp b13304 build at eight threads and `-dev none -ngl 0`.
GoAI verified all 64 decode logit rows and the first prediction after
pp128 bit for bit. Decode times include the logit hashing in both GoAI
arms. The llama.cpp benchmark used its own token stream.

The first 9B separate-process replay varied widely. Its medians were
17.37 tok/s on main and 15.44 tok/s with the native kernels.
The 9B decode row below uses 6 quiet alternating pairs
from 10 attempts, using a fixed limit of half a CPU core
of background load for both timed arms. The archive includes every
trial, including those above the background-load limit.

| Checkpoint | Workload | Original | Combined | llama.cpp |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | Decode | 17.27 tok/s | 17.51 tok/s | 21.17 tok/s |
| Qwen3.5-9B | Prefill 128 | 58.31 tok/s | 59.69 tok/s | 94.93 tok/s |
| Qwen3.5-2B | Decode | 48.81 tok/s | 51.30 tok/s | 74.51 tok/s |
| Qwen3.5-2B | Prefill 128 | 200.60 tok/s | 222.86 tok/s | 421.15 tok/s |

A convolution reference with a ragged channel count and an exceptional
activation checks the scalar tail and the recurrent checkpoint. The
reference also detects a deliberately unfused tap update. The 9B
decode result remains below the 90% target in #1797.

### Table lookup for resident ARM64 Q5_K codes

The M2 Pro resident path stores five-bit codes as byte offsets into
the float32 encodings of 32 through 63. One NEON table lookup supplies
the exponent and the code bits. The packed bias subtracts 32 times
the group gain, so the fused affine produces the same weight. Packing
checks that the adjusted bias is exactly representable and preserves
the original layout for weights that fail the check. The packed block
size and the projection reduction order stay the same.

For Qwen3.5-9B Q4_K_M on the M2 Pro, the native Q5_K probe measured
about 1.39 to 1.15 ms for the 4,096 × 4,096 DeltaNet projection and
2.71 to 2.25 ms for the 4,096 × 8,192 projection. The paired-output
variant and the separate-header layout showed no repeatable gain.

Go 1.27.5 used eight workers in the full model. Eight same-process
pairs of 24 decode steps had median paired gains of 1.44% on 9B and
1.48% on 2B. The ordinary and rebased formats produced identical
logits at all checked steps. Three separate pp128 runs per build,
with background load present, measured medians of 49.32 and 50.61
input tok/s on 9B and 200.12 and 209.25 on 2B. The first-prediction
logit hashes matched.

An unrelated local workload limited the eight-thread 9B decode replay
to one pair within the background-load threshold. In that pair the
original and rebased paths reached 15.98 and 16.98 tok/s. The quiet
llama.cpp b13304 sample with `-dev none -ngl 0` reached 20.92 tok/s.
This leaves the 90% CPU decode target in #1797 open.

### ARM64 Q4_K scale expansion for Qwen3.5

On the M2 Pro, the decode kernel widens four group scales with one
NEON table lookup. The I8MM prefill kernel uses the same lookup to
duplicate each pair of scales for two input rows. The packed weights
and the order of the integer dots and floating-point reductions are
unchanged.

Against dcbc9e850, 16 alternating pairs of single-worker calls to
the production kernels used 2,048 outputs and 4,096 input features.
The table reports median elapsed time per call. The last column is the
median of the paired speedups. All output bytes matched.

| Input rows | Original (µs) | Table lookup (µs) | Paired change |
| ---: | ---: | ---: | ---: |
| 1 | 108.76 | 106.08 | +2.37% |
| 2 | 364.97 | 366.23 | −0.19% |
| 4 | 372.89 | 355.39 | +4.87% |
| 8 | 579.84 | 563.34 | +2.97% |
| 16 | 1107.07 | 1081.26 | +2.53% |
| 32 | 2232.79 | 2202.89 | +1.71% |

With Go 1.27.5 and eight workers, Qwen3.5-9B and 2B Q4_K_M each
matched the baseline bit for bit across all 64 decode logit rows and
the first prediction logits after a 128-token prompt. Four runs per
build and workload used alternating order. Concurrent local tests
affected those timings, so the kernel speedups above apply only to
the projections.

A separate eight-thread comparison used the official llama.cpp b13332
macOS arm64 release with `-dev none -ngl 0 -t 8 -p 0 -n 64`. Only one
adjacent candidate and llama.cpp pair had median background CPU use
below half a core in both runs. GoAI reached 17.55 tok/s and llama.cpp
20.99 tok/s. GoAI hashed every logit row and llama-bench used its own
token stream. This sample falls short of the 90% target in #1797.

### Balancing packed Q5_K projections on M2 Pro

A single decoder can now distribute a large packed Q5_K matrix in
64-row chunks. A worker that finishes early claims another range.
Concurrent projections keep static partitions. Go attention callbacks
also keep one range per participant because their join counts callbacks.

On an M2 Pro with Go 1.27.5 and eight workers, a same-process crossover
used ten rounds of 24 decode steps with Qwen3.5 Q4_K_M. Each round
rotated or reversed the order of static assignment and three dynamic
chunk sizes. The table gives the median paired change from static
assignment. Other local tests were running during parts of the sweep.

| Checkpoint | 16 rows | 32 rows | 64 rows |
| --- | ---: | ---: | ---: |
| 9B | +10.84% | +8.31% | +12.02% |
| 2B | −0.39% | −0.25% | +1.28% |

Separate builds against 26b64051c matched all 64 decode logit rows
and the first prediction after 128 prompt tokens bit for bit on both
models. In four alternating 9B rounds against llama.cpp b13334
(`-dev none -ngl 0 -t 8 -p 0 -n 64 -r 1`), two candidate/reference
pairs had median background CPU use below half a core during the
approximate decode interval (the final 64-token duration sampled at
0.3 s intervals). They reached 17.71 vs 21.03 and 17.83 vs 20.96 tok/s.
GoAI hashed each logit row and llama-bench used its own token stream.
The static baseline encountered CPU contention in the second of those
pairs. The crossover gains under load do not predict idle speedup.
The 90% target in #1797 remains open.

### ARM64 short-prompt projection and Q6_K scale lookup

On Apple ARM64, a prompt that fits a single I8MM tile uses each
unpacked weight group immediately. Larger Q6_K tiles reuse the expanded
signed scales and weights. The single-row kernel uses a NEON lookup
table of scale bytes and their signs. No model storage format changes.

The M2 Pro used Go 1.27.5. Run the same benchmark on 86422c881 and
the candidate with `go test ./backend/cpuq8k -run '^$' -bench '^BenchmarkI8MMProjection$' -benchtime 170ms -cpu 1`.
Three interleaved runs per build gave these median times in µs for
2,048 outputs and 4,096 input features. The probe includes activation
packing, reuses output storage and forces I8MM. Other paths can select
AMX for large batches.

| Rows | Q4_K before | Q4_K after | Q6_K before | Q6_K after |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 361.4 | 204.8 | 335.7 | 274.3 |
| 4 | 347.9 | 312.0 | 426.6 | 381.4 |
| 6 | 441.0 | 418.6 | 530.8 | 494.4 |
| 8 | 545.3 | 549.7 | 611.8 | 609.0 |
| 10 | 764.6 | 770.3 | 867.9 | 718.5 |
| 12 | 794.2 | 793.0 | 826.7 | 826.2 |
| 32 | 2118.1 | 2084.5 | 2143.9 | 2036.3 |
| 128 | 9845.3 | 8044.2 | 11554.7 | 7578.7 |

For Qwen3.5 Q4_K_M with eight workers, alternate kernels in the same
process and time generation through the first token. The table shows
median paired throughput changes over six pairs per length, three at
128 tokens. Each pair used the same deterministic input tokens.
Qwen3.5 splits long prompts into chunks of at most 32 rows.

| Prompt tokens | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 24 | 32 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B | +7.35% | +6.46% | +5.50% | −0.94% | +1.79% | −0.20% | +0.25% | −1.05% | +0.55% | −0.66% |
| 2B | +5.37% | −0.18% | +2.53% | −0.39% | −0.14% | −2.01% | +2.97% | +4.11% | −0.72% | +1.54% |

All first-prediction logit hashes and 64 decode rows matched per
checkpoint. A native sanitizer probe compared each width from 2 to
512 against the original single-row kernel for both formats.
The real 248,320-output vocabulary projection used 16 alternating pairs
of 20 calls each. Median paired throughput rose 2.49% on 9B and 1.53%
on 2B with one worker. With eight workers the changes were −0.08% and
+0.13%, respectively.

Four alternating 64-step 9B runs used the official llama.cpp b13335
macOS arm64 build with `-dev none -ngl 0 -t 8 -p 0 -n 64 -r 1`.
Three pairs had median background CPU use below half a core in both
decode windows. Their medians were 17.65 tok/s for GoAI and 21.07 for
llama.cpp. The excluded pair measured 15.52 and 17.82. GoAI hashed
each logit row and llama-bench used its own token stream. The 90%
decode target in #1797 remains open.

### Sizing M2 Pro decode teams by total packed bytes

The single-row Q4_K and Q6_K paths now use the same worker selection
for one projection, a group of projections and a fused SwiGLU. Count
all packed matrices in the submission. On the M2 Pro the second
performance cluster becomes eligible at 4 MiB, a quarter of one
cluster's 16 MiB L2. Each SwiGLU worker still needs its own 256-value
hidden block. Unknown cache sizes keep the single-cluster limit.

The baseline was c95495cd1 with Go 1.27.5 and eight workers. Each
round rotated or reversed the order of the four scheduling policies.
The table shows median paired decode throughput changes for ten rounds
of 20 steps on Qwen3.5 Q4_K_M. Local background load varied.

| Checkpoint | 2 MiB | 4 MiB | 8 MiB |
| --- | ---: | ---: | ---: |
| 9B | +0.53% | +1.57% | +1.13% |
| 2B | +6.74% | +4.24% | +3.05% |

The 4 MiB policy won eight of ten rounds on 9B and nine on 2B.
The smaller threshold won on 2B, but a separate rotating set of Q4_K
matrices showed a 6.8% slowdown with eight workers on 2.25 MiB
projections. At 4.5 MiB the change was +0.4%, and at 9 MiB it was
+8.5%. Combining the exact Q5_K and Q4_K products in one submission
did not consistently improve decode and was left out.

Separate builds matched all 64 decode logit rows and the first prediction
after 128 prompt tokens bit for bit on both checkpoints.
Four alternating 64-step 9B pairs used the official llama.cpp b13335
macOS arm64 build with `-dev none -ngl 0 -t 8 -p 0 -n 64 -r 1`.
Two pairs had median background CPU use below half a core in both
decode windows. GoAI reached 18.02 and 18.05 tok/s versus llama.cpp
at 20.77 and 20.81. The other pairs reached 15.22 vs 21.11 and
16.16 vs 19.38 with background work during GoAI decode. GoAI hashed
each logit row and llama-bench used its own token stream. The low-load
median ratio was 86.7%, below the 90% target in #1797.

### Q8_0 projections in recurrent gates

Qwen3.5 uses two narrow Q8_0 projections per DeltaNet layer for beta and
alpha. CPUQ8K on M2 Pro can borrow one cluster of resident workers and
decode weights once for up to four input rows at a time. Each input
keeps the original ARM64 single-row FMA order and pairwise reduction.
A nonfinite output sends the projection back to GGUF.

On Go 1.27.5, run `go test ./backend/cpuq8k -run '^$' -bench '^BenchmarkQ8GateProjection$' -cpu 8 -count 4 -benchtime 250ms`.
The medians below use 32 outputs and 4,096 features, including output
allocation. The reference invokes GGUF once per input row.

| Rows | Reference (µs) | Native (µs) | Reference allocs | Native allocs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.54 | 3.53 | 13 | 3 |
| 4 | 46.93 | 5.75 | 64 | 3 |
| 32 | 375.46 | 66.89 | 512 | 3 |

In ten alternating same-process pairs of 28 decode steps, median paired
throughput changed by +1.49% on Qwen3.5-9B Q4_K_M and +0.02% on 2B.
The 9B candidate won seven pairs. Background activity varied and the
unpaired medians were 18.00 tok/s before and 17.82 after. Separate
builds against 4d7a44e03 matched all 64 decode logit rows and the first
prediction after 128 prompt tokens bit for bit on each model.

Six same-process pairs per prompt length measured generation through
the first prediction. These are median paired throughput changes.
Every logit digest matched for each checkpoint and prompt length.

| Checkpoint | 4 tokens | 8 tokens | 32 tokens | 128 tokens |
| --- | ---: | ---: | ---: | ---: |
| 9B | +3.46% | +3.37% | +2.64% | +2.85% |
| 2B | +2.33% | +0.14% | +1.07% | +1.37% |

Four alternating 64-step pairs on 9B used the official llama.cpp b13335
macOS arm64 build with `-dev none -ngl 0 -t 8 -p 0 -n 64 -r 1`.
Three pairs had median background CPU use below half a core in both
decode windows. Their medians were 18.28 tok/s for GoAI and 21.06 for
llama.cpp. The remaining pair measured 15.91 and 20.98. GoAI hashed
each logit row and llama-bench used its own token stream. The 90%
decode target in #1797 remains open.

### Scheduling Qwen3.5 recurrence by key head

A worker now convolves and normalizes its own query and key channels
and processes all the value heads that share them. Their convolution
windows, recurrent matrices and first-token checkpoints are disjoint.
For a single shared key head the decoder prepares the common query and
key first, then partitions the value heads. Prompt batches use Go
workers. Single-token decode can reuse one cluster of the M2 Pro
CPUQ8K projection team.

The initial scheduling sweep used Go 1.27.5, eight workers and eight
rotating rounds of 20 decode steps per configuration. Compared with
afeec6c55, the median paired changes on Qwen3.5 Q4_K_M were:

| Worker choice after grouping by key | 9B | 2B |
| --- | ---: | ---: |
| Go pool | +0.09% | +1.63% |
| One native cluster | +1.81% | +4.34% |
| Both native clusters | +0.74% | −3.81% |

Background work varied across rounds. On 128-token prefill, one native
cluster lost about 20% on both models. Grouping by key on the Go pool
instead gained 2.29% on 9B and 4.27% on 2B in three paired rounds.

To run the checkpoint benchmark, set `GOAI_BENCH_QWEN35_GGUF` to the
local Qwen3.5-9B Q4_K_M file. The 64-step loop uses fixed input IDs,
a new state and a warmed model. It excludes model loading and logit
hashing. Earlier timings that hashed every logit row inside the loop
are not directly comparable.

```sh
GOMAXPROCS=8 go test ./nlp -run '^$' -bench '^BenchmarkQwen35CPUDecode64$' -benchtime=1x -cpu=8 -count=1
llama-bench -m "$GOAI_BENCH_QWEN35_GGUF" -dev none -ngl 0 -t 8 -p 0 -n 64 -r 1
```

A separate correctness run hashed every float32 logit for all 64 steps.
The original and final builds matched bit for bit on 9B and 2B, including
the first prediction after a batched 128-token prompt. The 9B decode
SHA-256 was `d11376edeb5c42736ddccdec8f3fa3353b9758508d457c3901f1e0272d068344`.
The corresponding 2B digest was
`76446b21566dede33114f90f9fb6c3fad81cb6a84b4d71dd4115a11e66ef984f`.

The final build ran eight alternating 64-step pairs on the M2 Pro
with the official llama.cpp b13335 macOS arm64 release. In five pairs
the median background load stayed below half a core in both timing
windows. Their medians were 18.97 tok/s for GoAI and 21.09 for
llama.cpp (89.92%). Requiring every 0.3 s sample to stay below that
limit left three pairs, at 18.97 and 21.10 tok/s (89.87%).
This narrowly misses the 90% target in #1797. GoAI used the fixed
IDs above and llama-bench used its own token stream.

One of three alternating 128-token prefill pairs passed the stricter
load check. GoAI processed 64.80 input tok/s through its first greedy
prediction, using four 32-row chunks. llama-bench measured 94.88
input tok/s with `-p 128 -n 0`. These prefill timings cover different
work at the output head. A separate ten-round trial found no consistent
decode benefit from applying the output gate across adjacent heads.

### Qwen3.5 attention on the M2 Pro (#1797)

Single-query attention now borrows the resident projection workers.
It can use both performance clusters from 128 visible tokens onward.
Multi-query prefill retains the Go worker pool. The ARM64 gate rounds
each sigmoid to float32 before multiplying. From 256 visible tokens,
the vectorized softmax exponential shares the existing ARM64 polynomial.
The sum still accumulates in token order, including any scalar tail.

The scheduling probe used the first full attention layer of each Q4_K_M
checkpoint, a deterministic synthetic KV history and eight rotating
rounds. For example, on 9B at 4,096 visible tokens the one-cluster
variant took 3.01 ms and the two-cluster variant 1.74 ms. On 2B the
corresponding times were 0.95 and 0.53 ms. Both used the vectorized
gate and exponential. All checked layer outputs matched at eleven
context lengths from 1 through 4,096.

For the full model comparison, the M2 Pro ran Go 1.27.5 and the official
macOS arm64 llama.cpp b13335 binary. GoAI used eight workers, fixed
input IDs and a warmed model. llama-bench used its own token stream
with `-dev none -ngl 0 -t 8 -p 0 -n 64 -r 1`. Logit hashing was outside
the timed runs. Separate builds compared every float32 logit to
3c85e55a2 over 64 decode steps and after a 128-token prompt on both 9B
and 2B. The hashes matched the preceding section.

Ten 64-step pairs alternated which engine ran first. For the quiet
comparison, every 0.3 s sample of background CPU use had to stay below
half a core during both decode windows. Four pairs passed. Their
medians were 19.114 vs 21.048 tok/s, or 90.81%. The median of their
paired ratios was 90.74%. With a median-load filter instead of a peak
filter, six pairs passed and the ratio of medians was 91.02%.

| Pair | GoAI tok/s | llama.cpp tok/s | Peak background CPU (% of one core) |
| ---: | ---: | ---: | ---: |
| 1 | 19.097 | 21.124 | 46.4 |
| 2 | 19.183 | 20.219 | 125.9 |
| 3 | 19.067 | 21.005 | 34.3 |
| 4 | 16.469 | 21.137 | 114.3 |
| 5 | 16.460 | 20.030 | 135.9 |
| 6 | 19.221 | 20.995 | 22.7 |
| 7 | 16.475 | 20.165 | 136.9 |
| 8 | 19.130 | 21.091 | 19.6 |
| 9 | 16.404 | 21.095 | 135.1 |
| 10 | 18.797 | 20.619 | 177.1 |

For 128-token prefill, two of three alternating pairs passed the same
peak-load filter. GoAI processed 64.66 input tok/s through its first
greedy prediction using four 32-token chunks, and llama-bench reported
95.99 input tok/s with `-p 128 -n 0`. These measurements include
different output-head work. The remaining pair measured 63.11 vs
94.24 tok/s. The issue's 90% criterion applies to decode only.

A 513-token prompt exercised both the longer attention path and a
single-row tail. All four subsequent prediction hashes matched the
baseline on both models. In four 300 ms runs of
`BenchmarkQwen35AttentionGate`, the 256-element gate median fell from
1,618 to 461 ns without allocations. This isolated speedup does not
apply to the whole decoder.

## DeepSeek-V2-Lite single-sequence CPU generation on M2 Pro

DeepSeek-V2-Lite-Chat Q4_K_M selects six of 64 routed experts per token. On the eager CPU decoder, skipping the zero-weight expert terms reduced the median time for a fresh prompt and 24 generated tokens from 40.67 s to 5.41 s. Measurements used Go 1.27.5, CGO disabled, eight Go workers, 32 GB of unified memory and a 12-core M2 Pro. The checkpoint was the 10,364,416,320-byte [second-state GGUF](https://huggingface.co/second-state/DeepSeek-V2-Lite-Chat-GGUF/blob/fbba16c9ee1ba016b0ab083938acb7be061f970f/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf), SHA-256 `30b4fb4ab1fbe1c6a827303ea898296c9faf8f54d6cdf8b9fbdda7a7ebfb292a`.

Each column is a fresh process in execution order. Each request started at position zero. The first generation and tokenizer setup appear separately in the last row. Timings include CPU inference, greedy choice and hashing each full vocabulary of logits.

| Wall time per call | Dense | Sparse | Sparse | Dense |
| --- | ---: | ---: | ---: | ---: |
| What is the capital of France? (7 prompt tokens) | 37.03 s | 6.93 s | 5.35 s | 34.85 s |
| Write a simple Go function. (6 prompt tokens) | 44.31 s | 5.48 s | 4.40 s | 51.06 s |
| One-token warmup plus tokenizer setup | 7.24 s | 2.19 s | 1.27 s | 2.20 s |

For each prompt, all 24 output token IDs and all 24 complete float32 vocabulary digests agreed across the four runs. All 64 router scores enter softmax, and selected experts retain their original accumulation order. The first eligible decode checks the frozen GGUF bank scales. Inactive experts with nonfinite scales, extreme inputs, operator overrides and recording contexts use the dense reference. The measured decoder operates on CPU and has independent state per call.

To reproduce, build the same [driver](../testdata/quant_cpu_decode/deepseek.go) in each checkout. The baseline was `a96fd24a9`. Set `DRIVER` to the absolute path of the driver, including when building the baseline.

```sh
CGO_ENABLED=0 go build -o /tmp/deepseek-compare "$DRIVER"
GOMAXPROCS=8 /tmp/deepseek-compare "$MODEL"
```

## DeepSeek CPU expert-row packing

On 2207d42d3 the eager `QuantDeepSeekV2.Forward` computed every expert
for every prompt row. The router had already assigned zero weight to
most of those outputs. The mapped DeepSeek-V2-Lite-Chat Q4_K_M model
selects six of 64 experts in each of 26 routed layers. GoAI's host MoE
kernel gathers rows belonging to an expert, evaluates the packed batch,
and combines outputs in ascending expert order. Unsloth uses per-expert
token counts and gather indices in its grouped matrix interface.
[Unsloth grouped GEMM source](https://github.com/unslothai/unsloth/blob/857dc7921ca1464a9cad96ef6aac150411e531c5/unsloth/kernels/moe/grouped_gemm/interface.py#L286).

Changing the physical batch size can change the dot product. The first
unrestricted grouping trial changed FP32 bits in all 86 trained score
rows, although every greedy ID matched and maximum softmax total
variation was below 0.000002. Give an isolated row a zero padding row
so the CPU projection stays on its batch path. In the native SIMD build,
preserve the K-quant dispatcher’s row and work thresholds. The measured
gate/up shape needs at least 16 rows when the original batch qualified.
Discard padded outputs before reduction. A native Q4_K down projection
can change precision because an unselected SwiGLU product exceeds the
half-operand range. That case retains the dense forward. Existing
frozen-bank bounds, finite activation checks, recording contexts and
operator overrides govern eligibility.

Use eight Go workers, Go 1.27.5, the 19-core M2 Pro with 32 GiB, and
the local 10,364,416,320-byte checkpoint with SHA-256
`5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4`.
Select the CPU backend and open the mapped GGUF. After two warm-up
tokens, evaluate independent prompts from position zero. Time until
`Forward` returns the complete [tokens, 102400] FP32 array. Hash the
array outside the timer. Run parent, candidate, candidate, parent in
fresh processes for each configuration. The table gives median seconds.

| Tokens | Portable parent | Portable grouped | SIMD/AMX parent | SIMD/AMX grouped |
|---:|---:|---:|---:|---:|
| 4 | 4.007 | 0.833 | 4.277 | 0.831 |
| 16 | 4.169 | 1.842 | 2.187 | 1.079 |
| 64 | 8.412 | 3.891 | 3.747 | 1.520 |
| 512 | 37.148 | 7.634 | 16.971 | 3.720 |

At 512 tokens, a separate dispatch trace counted 851,968 dense expert
rows and 79,872 selected rows. The portable build executed 79,872 and
the SIMD build executed 80,576 including padding. At 64 tokens the
corresponding selected and SIMD execution counts were 9,984 and 25,505.
Cumulative Go heap allocations at 512 tokens fell from 49.56 to 8.43 GiB
in the portable build and from 42.14 to 9.47 GiB in the SIMD build.

All 960 full-vocabulary rows across the primary and held-out histories
were byte-identical to their respective parents in both configurations.
A separate serial `DecodeStep` control agreed on all 86 primary top
tokens but had different FP32 bits on every row. The timing claim applies
to full-prompt scoring.

Use llama.cpp b13435 with the same GGUF and explicit IDs, eight CPU
threads, zero GPU layers, F32 KV, flash attention off and every prompt
row requested. The independent graph returned its logits in 0.44 s at
64 tokens and 3.47 s at 512 tokens, medians of two samples after warm-up.
On the 86 primary rows both Go configurations matched 81 top tokens
and passed 79 distribution checks (cosine ≥0.995, softmax TV ≤0.10).
On the separate 512-token guide, portable GoAI matched 472 top tokens
and passed 358 distribution checks. SIMD GoAI matched 469 and passed
351. The parent had the same score bytes and the same discrepancies.

```sh
export GOAI_BENCH_DEEPSEEK_GGUF=/path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
GOMAXPROCS=8 CGO_ENABLED=0 go test ./nlp -run '^$' -bench '^BenchmarkDeepSeekCPUForward$' -benchtime=2x
GOMAXPROCS=8 GOEXPERIMENT=simd CGO_ENABLED=1 go test ./nlp -run '^$' -bench '^BenchmarkDeepSeekCPUForward$' -benchtime=2x
```
