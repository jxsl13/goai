# Low-level perf notes: internal/simd, internal/npy, format/*

Measured techniques from the last-percentile pass over the SIMD primitives and
the untrusted-input parsers (§V22: every change A/B'd with
`go test -bench -benchmem -count=3`; non-wins reverted per §C3). Machine:
Apple M2 Pro, Go 1.26, `CGO_ENABLED=0`. Benchmarks live next to the code as
guards (`internal/simd/simd_*_bench_test.go`, `internal/npy/npy_bench_test.go`,
`format/safetensors/bench_test.go`, `format/gguf/bench_test.go`).

## Techniques that won

### 1. Bounds-check elimination by re-slicing to a shared length
`internal/simd/simd.go` — the portable elementwise loops carried two bounds
checks per iteration (`a[i]`, `b[i]`). Re-slicing the inputs up front

```go
a = a[:len(dst)]
b = b[:len(dst)]
for i := range dst {
	dst[i] = a[i] + b[i]
}
```

lets the compiler prove all three accesses in range. AddF64 4K: 1799→1237
ns/op; 256K: 115.1→83.0 µs (~1.45×). The same file-local trick — indexing a
subslice whose length the compiler knows (`y := dst[base : base+8]`,
`blk[b*34 : b*34+34]`) — paid off across the gguf dequant loops (Q8_0 1.35×,
Q4_0 1.22×, Q2_K 1.09×, MXFP4 1.16×, IQ4_NL 1.17×, IQ1_S 1.05×). Canonical
references: go101's BCE chapter (go101.org/optimizations/5-bce.html) and
Ardan Labs "Bounds Check Elimination In Go". Verify with
`go build -gcflags="-d=ssa/check_bce/debug=1"`.

Counterexample (§C3 revert): `dequantQ3_K` resisted both the subslice form
and a branchless rewrite — its `h := 4; if hm[l+g]&m != 0 { h = 0 }` select
already compiles to a CSEL on arm64, and both "optimizations" measured ~4%
slower in a same-binary A/B. The original loop stands, with a NOTE.

### 2. Branchless sign application for data-dependent bits
`format/gguf/iq2*.go, iq3*.go, q5k.go` — the i-quant sign bits and Q5_K
high bits are effectively random per element, so `if bit { v = -v }` /
`if bit { lo += 16 }` mispredicts ~50% of the time. IEEE negation is exactly
a sign-bit flip, so

```go
sbit := (uint32(signs>>k) & 1) << 31
y[k] = math.Float32frombits(math.Float32bits(db*gridRow[k]) ^ sbit)
```

is branch-free and bit-exact (parity verified old-vs-new on random blocks).
Effect: IQ2_XXS 970→227 µs (4.3×), IQ2_XS 4.3×, IQ2_S 4.5×, IQ3_XXS 4.9×,
IQ3_S 5.0×, Q5_K 223→183 µs (1.2×, via `|` of the shifted qh bit).
The lesson from Q3_K (above): only replace a conditional the compiler did
NOT already turn into a conditional-select — always A/B.

### 3. Lookup tables for small input domains
- `format/gguf/gguf.go`: f16→f32 has a 65536-value domain; a 256 KiB
  `[1<<16]float32` table (same approach as ggml's `ggml_table_f32_f16`),
  built at init FROM the reference bit-manipulation converter so they cannot
  drift. F16 tensor decode 561→347 µs (1.6×); every per-block scale load in
  the quant decoders also benefits.
- `format/safetensors/fp8.go`: FP8 has a 256-value domain; two
  `[256]float32` tables built at init from the reference decoders replaced
  per-element float64 `Ldexp` math. Whole-file F8 load: 4.0→0.62 ms (6.4×).

### 4. Bulk storage access instead of per-element AtF64/Unravel dispatch
The known §base-perf anti-pattern, found twice more:
- `format/gguf/quant.go` Quantize built its f32 input with
  `t.AtF64(tensor.Unravel(i, shape)...)` per element → `copy` from
  contiguous F32 storage (or a single F64 widening loop). Whole Quantize:
  Q8_0 1.87→0.78 ms, Q4_K 1.88→0.76 ms (2.4–2.5×).
- `format/gguf/quant_matmul.go` QMatMul read x through `AtF64(mi, ki)` in
  the K-loop → hoisted contiguous `[]float32`/`[]float64` row slices.
  M=1: 339→129 µs (2.6×); M=16: 4.23→1.27 ms (3.3×).
- `format/gguf/writer.go` f32Data non-F32 branch: same fix, F64 tensor
  write 1.30→0.30 ms (4.3×).
- `format/gguf/gguf.go` `decodeTensor` **read** path was the last reader still
  decoding verbatim F32 per element
  (`math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))`) — safetensors,
  npy and pytorch already had the verbatim `rawCopyLE` bulk copy; gguf missed it.
  On a little-endian host the GGUF data section *is* the F32 bit layout, so the
  decode is one `copy` (added a local `rawCopyLE`, big-endian element-wise
  fallback). F32 2890→9757 MB/s (**3.4×**, now above safetensors' 8.4 GB/s and
  within ~1.3× of gguf-py's 12.2). F16 cannot memmove (it widens F16→F32), but
  the *read* was still per-element: bulk-copy the halfwords into an aligned
  `[]uint16` then table-convert sequentially → 1.53× (the `f16ToF32` table
  lookup itself is the remaining, inherently scattered, per-element cost).
  Class-audit lesson: when a bulk-decode fix lands, apply it to **every** sibling
  reader — one straggler carried the slow path for a year.

### 5. Bulk encode instead of per-element Buffer.Write
- `format/safetensors/safetensors.go` Save paid a `bytes.Buffer.Write` call
  per 2–8-byte element AND materialized the whole data section in memory.
  Now: offsets are computed in a first pass, the header is emitted, then each
  tensor is encoded through a fixed 256 KiB scratch chunk written directly to
  w. SaveF32 1M: 3.60→1.44 ms (2.5×), 12.6→4.5 MB and 33→15 allocs per call.
- `format/npy/npy.go` writeData: same per-element `bufio.Write` pattern,
  same chunked fix. SaveF32 1M: 3.38→1.28 ms (2.6×).

### 6. Chunked streaming instead of full-size intermediate buffers
`internal/npy/npy.go` Read/Write moved from "allocate payload-sized []byte,
convert in a second pass" to streaming through a fixed 256 KiB chunk.
Time is a wash to slightly better (WriteF64 1.85→1.61 ms measured
back-to-back; ReadF32/F64 within noise), but transient memory halves
(Read 16.8→8.7 MB per 1M-f64 call; at the §V15 numel cap the old code
allocated payload×2 ≈ 512 MB, now payload + 256 KiB). Chunk-size probes:
64 KiB was worse for f64 (more ReadFull round-trips than the decode
amortizes); 256 KiB is the sweet spot here.

### 7. Decode-loop form: the multiplied-index form is already optimal
Micro-benchmarked four forms of the `[]byte`→`[]float64` loop (1M elems):
open `buf[i*8:]` 322 µs ≈ two-index `buf[i*8:i*8+8]` ≈ capped-hint
`p := buf[:8*n:8*n]` — but the pointer-walk form `p = p[8:]` per element was
1.7× SLOWER (563 µs): it serializes the loop on the slice-header update.
Keep `binary.LittleEndian.UintNN(buf[i*k:])`; on little-endian arm64/amd64 it
compiles to a bare load. **Scope:** this is the optimal form only when the loop
must actually *decode* — i.e. the on-disk type differs from the storage type
(F16→F32 widening, quant unpacking). For a **verbatim-bit** dtype (F32→F32,
F64→F64) the whole loop is unnecessary: the LE bytes already are the layout, so
`rawCopyLE` (§4) is one memmove and wins ~3–4× outright. Reach for the
per-element form only after ruling out the bulk copy.

## Bench-hygiene note
Two sessions of contradictory chunking numbers (npy §6) traced to thermal /
concurrent-load drift between runs, NOT to the code: an "A" measured minutes
before its "B" on a loaded machine can lie by 10–30%. For close calls, put
old and new implementations in the SAME bench binary (temporary
`zz_ab_test.go` with a copied old function + parity test) and interleave.

## Security fixes found during the pass (§V15 class)
FOUR parsers capped a hostile shape/dim product with a POST-multiply check —
which itself wraps the accumulator (2^24·2^40 = 2^64 ≡ 0 in uint64;
2^30·2^34 = 2^64 ≡ 0 in int64; 2^40·2^40 = 2^80 ≡ 0), so a crafted header
passed the cap and the loader returned a nil-error tensor whose shape claims
2^64+ elements over EMPTY storage (downstream indexing via shape.Numel()
would then read out of bounds). Fixed with the division-form guard
`if d != 0 && numel > cap/d { reject }` BEFORE multiplying — the same
discipline as the §B47 subtraction-form offset checks:
- `internal/npy/npy.go` (regression: `TestHostileNumelOverflow`)
- `format/npy/npy.go` (regression: `TestHostileNumelOverflow`)
- `format/safetensors/safetensors.go` (regression: `TestHostileNumelOverflow`)
- `format/gguf/gguf.go` (regression: `TestHostileDimProductOverflow`)
Class-audit note (§integration-audit): the pattern recurred across every
sibling parser — any future size/count cap must use the division (or
subtraction) form, never check after the arithmetic.

## Session: per-element odometers and row-slice matrices (perfscan PS4005/PS4006)

Eighteen measured wins, all bit-identical by construction (index arithmetic or
traversal reordering only — no operand or ordering change), each an interleaved
A/B with a file-copy toggle and an unaffected control benchmark in the same run.

| site | before → after | factor |
|---|---|---|
| `backend/cpu` general broadcast | 1303174 → 246575 ns | 5.29× |
| `backend/einsum` byte-keyed maps → `[256]` arrays | 4608760 → 1002231 ns | 4.60× |
| `backend/ref` IPO loss devirtualized | 37183 → 5026 ns | 7.40× |
| `backend/ref` solvespd flat + devirt | 354615 → 165190 ns | 2.15× |
| `tensor` strided gather (`gatherCast`) | 644021 → 205342 ns | 3.14× |
| `backend/ref` argmax-axis | 1309029 → 733543 ns | 1.78× |
| `backend/ref` DPO/KTO devirtualized | 163676 → 104032 ns | 1.57× |
| `backend/ref` cholesky flat factor | 496002 → 332019 ns | 1.50× |
| `backend/ref` GRPO / CPO | 209776 → 136247 / 106298 → 71461 ns | 1.54× / 1.49× |
| `backend/ref` qr flat factor | 22358 → 16607 ns | 1.35× |
| `backend/ref` PPO-clip devirtualized | 138116 → 112036 ns | 1.23× |
| `linalg` Pinv devirtualized | 1369432 → 1131386 ns | 1.21× |
| `internal/linalg` SymEig flat Jacobi | 3207032 → 2661654 ns | 1.20× |
| `backend/ref` svd flat Jacobi | 711358 → 603454 ns | 1.18× |
| `linalg` LU.Solve shared scratch | — | 17× fewer allocs (135→8) |
| `classic` GMM PredictProba scratch | — | allocs halved (4098→2051) |

### The two patterns, and where each stops paying

**Per-element odometer (PS4005).** An N-D coordinate walk ticked once per element.
The innermost axis has a constant stride across a run, so the run is one straight
walk — a copy at stride 1, a fill at stride 0 — and the odometer need only tick per
run. Bit-identical because the innermost axis contributes
`inner*stride − stride*inner = 0` to the offset over a full run.

**Row-slice matrix (PS4006).** A `[][]T` pays one allocation per row, and a column
walk (`m[k][p]`, k varying) then dereferences one heap row per step. Flattening to
`[rows*cols]` makes it a constant stride through one allocation.

PS4006 went five-for-five and then **lost**: flattening `classic/linalg.go`
cholSolve measured 0.93×, because an OLS fit is dominated by the O(N·d²) Gram-matrix
build and the O(d³) factorization it flags is a small share of it. The flatten pays
when the flagged loop IS the enclosing operation's work. Cheaper mitigation when it
is not: hoist `row := m[i]` above the inner loop — `classic/naivebayes.go` and
`gmm.go` already do this, which is why they were declined.

### Bench-hygiene, reinforcing the note above
The same baseline measured 206765 ns standalone, 133412 ns in one interleaved round
and 163676 ns in another. Only the A-vs-B comparison WITHIN a round means anything.
Controls drifted up to 9% and twice moved opposite to the effect — which strengthens
rather than weakens a win measured under worse conditions. One early result was
discarded entirely when an untouched control moved 46.4 → 37.0 µs on its own.

## Paired Metal IQ2 codebook loads

On the M2 Pro, the IQ2 decode kernel loaded the two adjacent codebook
quartets together and applied their sign masks in one vector operation.
The resident matvec test used one activation, 4,096 inputs and 65,536
outputs, and compared the two kernels in alternating order against a
roughly 185 GB/s read probe. The TinyLlama tests used the same GGUF per
format for both GoAI implementations and llama.cpp b13171.

| Format | Original matvec GB/s | Paired matvec GB/s | Paired share of probe | Original TinyLlama tg128 tok/s | Paired TinyLlama tg128 tok/s | llama.cpp tg128 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ2_XXS | 109.4 | 117.5 | 63.5% | 234.1 | 242.9 | 185.3 |
| IQ2_XS | 114.0 | 124.4 | 67.4% | 214.8 | 231.1 | 169.9 |
| IQ2_S | 131.9 | 129.9 | 70.2% | 209.6 | 223.4 | 165.4 |

Each TinyLlama row is the median of six GoAI decode samples and two
llama.cpp runs with three repetitions each. The two GoAI versions
produced identical output digests for every format. The existing scalar
reference test covered mapped weights with both full and partial row
tiles. Flipping one sign mask caused the test to fail for all three IQ2
formats.

The 70% matvec target remains open for IQ2_XXS, IQ2_XS, IQ1_S, and IQ1_M
in [#1823](https://github.com/jxsl13/goai/issues/1823).

## Wide Metal IQ1 decode

The M2 Pro IQ1 kernels copy four codebook entries at a time into threadgroup
memory. Projections with at least 4,096 inputs and 32,768 outputs use the
full-tile kernel for complete tiles and a guarded dispatch for any remaining
rows. Smaller projections retain one dispatch.

| Format | 65,536 outputs, GB/s before → after | 65,537 outputs, GB/s before → after | TinyLlama tg128, tok/s before → after | llama.cpp b13304 tg128, tok/s |
| --- | ---: | ---: | ---: | ---: |
| IQ1_S | 122.15 → 123.54 | 105.25 → 118.85 | 243.42 → 248.69 | 174.82 |
| IQ1_M | 117.90 → 119.12 | 108.52 → 115.22 | 227.58 → 231.88 | 163.66 |

The resident matvec used one activation and 4,096 inputs. The 65,536-output
measurements reached 66.6% and 65.2% of the read probe, respectively.
The TinyLlama medians use the same GGUF per format and three runs per engine.
GoAI generated identical output before and after the change. The mapped test
agreed with the scalar reference at both dispatch boundaries. Deliberately
omitting the tail weight offset failed at the final row for both formats.

## Prebiased Metal IQ1_M codebook

The M2 IQ1_M decoder uses an expanded half-precision codebook for
projections with at least 4,096 inputs and 4,096 outputs. Each entry
already includes the default ternary bias. Codes with the other bias
subtract a quarter, and the activation permutation is shared across rows.

| Inputs | Outputs | Original GB/s | Prebiased GB/s |
| ---: | ---: | ---: | ---: |
| 4,096 | 65,536 | 119.20 | 120.81 |
| 4,096 | 32,769 | 105.61 | 111.64 |
| 7,168 | 4,096 | 88.78 | 100.68 |
| 8,192 | 32,769 | 108.81 | 115.52 |

Each row is the median of three interleaved runs on an M2 Pro. The
65,536-output measurement reached 65.3% of the read probe. The restricted
dispatch avoids the smaller projections where the unrestricted layout
reduced TinyLlama decode throughput. The mapped scalar reference agreed
across complete and partial tiles, and deliberately swapping the quarter
correction for an eighth failed the wide IQ1_M test.

## Packed sign arithmetic for Metal IQ2_S decode

The IQ2_S decoder extracts each adjacent sign pair into bits 0 and 2,
then uses one vector multiplication and mask to put the two signs into
their existing codebook lanes. The arithmetic applies both signs
before the paired dot products.

Measurements used Go 1.27.5 on the M2 Pro, one resident activation,
three interleaved runs, and a read probe of about 185 GB/s. Every
sampled output bit matched at complete and ragged row counts.

| Inputs × outputs | Original GB/s | Packed signs GB/s | Packed share of probe |
| ---: | ---: | ---: | ---: |
| 2,048 × 2,048 | 62.85 | 72.56 | 39.37% |
| 2,048 × 5,632 | 93.64 | 105.95 | 57.25% |
| 2,048 × 32,000 | 118.51 | 134.29 | 72.72% |
| 5,632 × 2,048 | 74.76 | 88.88 | 48.22% |
| 4,096 × 4,096 | 103.74 | 112.41 | 60.82% |
| 4,096 × 8,193 | 100.35 | 105.50 | 57.11% |
| 4,096 × 65,536 | 138.87 | 146.11 | 79.28% |

The 2,048-input, 32,000-output projection crossed the 70% bandwidth
target. The mapped scalar test covered both input widths and partial
tiles. Dropping the upper sign bit caused that test to fail.

| TinyLlama format | Original tg128 tok/s | Packed tg128 tok/s | llama.cpp b13304 tg128 tok/s |
| --- | ---: | ---: | ---: |
| IQ2_S | 221.49 | 222.11 | 167.28 |
| IQ2_XS | 227.88 | 227.28 | 164.87 |

Each model row used the same GGUF for three alternating runs and
identical greedy output between the two GoAI versions. The IQ2_XS
checkpoint is the control for the format-specific shader change.

Here is the current seven-format coverage at 4,096 × 65,536. IQ2_S
uses the new shader. The other formats use the current main baseline.

| Format | Resident matvec GB/s | Read-probe share |
| --- | ---: | ---: |
| IQ2_XXS | 117.56 | 63.43% |
| IQ2_XS | 124.68 | 67.52% |
| IQ3_XXS | 149.93 | 81.09% |
| IQ1_S | 123.48 | 66.89% |
| IQ3_S | 166.17 | 90.01% |
| IQ2_S | 146.11 | 79.28% |
| IQ1_M | 120.59 | 65.29% |

The other measured variants included sign lookups, padded and
split codebooks, and precomputed IQ1 activation dots. The exact IQ1
activation-dot tables reached only 8–9% of the probe in that sweep.
The narrower byte grids traded half loads for integer conversion and
reached 42–45%. The IQ2_XS wire-order experiment reached 69.6% and
changed the projection bits. IQ2_XXS, IQ2_XS, IQ1_S, and IQ1_M
remain below 70% in [#1823](https://github.com/jxsl13/goai/issues/1823).

## Whole-model IQ results on the M2 Pro

GoAI at `5862d8a53` used Go 1.27.5. The comparison used the
official llama.cpp b13304 build on the same TinyLlama-1.1B GGUF in
each row. The four IQ files were re-quantized from the same
Q4_K_M input using one importance matrix. The two interleaved
process runs per engine each contained three repeats. GoAI timed
`StepNLast` at 512 prompt tokens. Its greedy decode timing
includes the first prediction from a one-token seed and reports the
128 subsequent steps. `llama-bench` used `-ngl 99 -fa on -p 512 -n 128`
with its benchmark input tokens.

| Checkpoint | GoAI pp512 tok/s | llama.cpp pp512 tok/s | GoAI tg128 tok/s | llama.cpp tg128 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 2,279.24 | 2,220.05 | 201.17 | 195.49 |
| IQ2_XXS | 2,263.82 | 2,178.42 | 238.55 | 185.41 |
| IQ2_XS | 2,251.63 | 2,169.54 | 236.27 | 168.44 |
| IQ1_S | 2,261.84 | 2,238.97 | 249.74 | 173.09 |
| IQ1_M | 2,255.55 | 2,189.86 | 232.02 | 163.70 |

In the four IQ checkpoints, the named IQ format accounts for 61–77%
of tensor payload bytes. Its projection shapes are 2,048 × 256,
2,048 × 2,048, 2,048 × 5,632 and 5,632 × 2,048. The separate
4,096 × 65,536 test reached approximately 63%, 67%, 67% and 65%
of the read probe for the four IQ formats in table order.

The 4,096 × 65,536 screen found that compact static signed
quartets traded arithmetic for extra dependent table loads.
The table path reached 35.0% of the probe for IQ2_XXS and
51.0% for IQ1_S. Packed band loads, three-output teams, and
quartet-first accumulation gave no repeatable improvement on that
shape. The original decode path remains the baseline for
[#1823](https://github.com/jxsl13/goai/issues/1823).

## Metal IQ2_XXS and IQ2_XS sign expansion

The decoder duplicates each sign byte at bit positions 10 and 24 with
one multiplication. Four shifts then align the sign pairs with bits 15
and 31 of the packed half lanes. IQ2_XXS also reads the four indices of
a band together using two aligned 16-bit loads.

On an M2 Pro with Go 1.27.5, the resident matvec below used one input
row. Each entry is the median of three interleaved process runs against
`dfbc09e63`. Each process timed six groups of eight projections with
GPU timestamps after a warm-up. The final column uses the read probe
from each process.

| Format | Inputs × outputs | Baseline GB/s | New GB/s | New probe share |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XXS | 2,048 × 5,632 | 89.59 | 95.40 | 51.67% |
| IQ2_XXS | 4,096 × 8,193 | 98.95 | 104.73 | 56.62% |
| IQ2_XXS | 4,096 × 65,536 | 117.45 | 126.56 | 68.46% |
| IQ2_XS | 2,048 × 5,632 | 98.25 | 105.25 | 56.95% |
| IQ2_XS | 4,096 × 8,193 | 100.83 | 113.34 | 61.11% |
| IQ2_XS | 4,096 × 65,536 | 124.62 | 131.30 | 70.97% |

All output bits matched across seven shapes per format. Removing the
upper copy of the sign byte failed the mapped scalar-reference tests
for both formats at 256 and 257 outputs. IQ2_XS crossed the 70% target
at 4,096 × 65,536. IQ2_XXS still falls short on that shape.

## Interleaved Metal IQ decode lanes

For IQ2_XXS, IQ2_XS and IQ3_S, four adjacent SIMD lanes now consume
the same input band for different output rows. Each row still uses eight
lanes. Multiplying each XOR shuffle distance by four preserves the
addition order within that row.

On the M2 Pro with Go 1.27.5, the resident 4,096 × 65,536 matvec
used one input row and eight projections per GPU timestamp. Each column
reports the median of three interleaved process runs with six timed
samples after warm-up. The baseline was `a28f9b1c4`.

| Format | Baseline GB/s | New GB/s | New read-probe share |
| --- | ---: | ---: | ---: |
| IQ2_XXS | 126.59 | 139.96 | 75.75% |
| IQ2_XS | 131.19 | 145.71 | 78.88% |
| IQ3_S | 166.39 | 170.98 | 92.41% |
| IQ3_XXS | 149.87 | 149.72 | 80.94% |
| IQ2_S | 146.39 | 146.54 | 79.30% |
| IQ1_S | 123.43 | 123.32 | 66.68% |
| IQ1_M | 120.66 | 120.66 | 65.25% |

The three interleaved formats gained 2.3–14.7% across a separate sweep
of seven shapes each, including 4,096 × 8,193. All output hashes matched.
Using the original shuffle distances with interleaved lanes failed the
mapped scalar checks at both 256 and 257 outputs for all three formats.

IQ1_S and IQ1_M remain below the 70% target in [#1823](https://github.com/jxsl13/goai/issues/1823).
Interleaving reduced IQ1_S bandwidth. Doubling the number of SIMD groups
for IQ1_M raised the 65,536-output result but reduced the 32,769-output
result from 111.08 to 103.27 GB/s.

## Wide IQ1 decode on M2 Pro

For at least 4,096 inputs and 65,536 IQ1_S or 49,152 IQ1_M outputs,
each lane now computes eight rows from the shared 32 KiB half grid.
The additional work per group amortizes the grid load. Smaller projections
need more independent groups to keep the GPU busy. At 4,096 × 4,096,
forcing eight rows reduced IQ1_M from 97.13 to 80.53 GB/s.

IQ1_S interleaves row teams in pairs, advances through the weight blocks
and computes one bias correction per band. IQ1_M retains contiguous teams
and a separate correction per eight weights. The pipeline cache distinguishes
both formats, tile sizes and tail handling.

The [#1823](https://github.com/jxsl13/goai/issues/1823) check used Go 1.27.5,
baseline `e77192136`, one resident activation and 4,096 × 65,536 weights.
Each process measured six GPU timestamps after warm-up, eight projections
per timestamp. Results are medians over three interleaved process runs
per build, seven for IQ1_S. The last column uses each process's read probe.

| Format | Baseline GB/s | New GB/s | New read-probe share |
| --- | ---: | ---: | ---: |
| IQ1_S | 123.09 | 128.89 | 70.45% |
| IQ1_M | 120.59 | 134.32 | 72.72% |
| IQ2_XXS | 139.97 | 139.71 | 75.44% |
| IQ2_XS | 144.67 | 144.10 | 78.91% |
| IQ2_S | 146.56 | 146.39 | 79.06% |
| IQ3_XXS | 149.79 | 149.79 | 81.03% |
| IQ3_S | 171.17 | 171.19 | 92.58% |

IQ1_S was close to the threshold. In an independent check, nine of
17 runs met the preselected 184 GB/s minimum read probe. Their median
was 129.60 GB/s and 70.21% of the probe. Individual runs varied.
At 65,537 outputs, the extra tail dispatch brought IQ1_S to 66.90%
and IQ1_M to 69.02%. At 128,256 outputs they reached 73.60% and 76.03%.

All 15 measured format and shape combinations matched the baseline
output bits. The mapped scalar checks detected a broken SIMD reduction
for all seven formats and a shared four/eight-row pipeline cache key
at the IQ1_M tile transition.
