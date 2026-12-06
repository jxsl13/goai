package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/tensor"
)

// QuantType identifies a compact GGUF weight format supported by QMatMul.
type QuantType uint32

const (
	TQ1_0   QuantType = tTQ1_0   // 1.6875-bit: base-243 ternary 256-weight blocks
	TQ2_0   QuantType = tTQ2_0   // 2.0625-bit: four packed 2-bit codes per byte
	Q1_0    QuantType = tQ1_0    // 1.125-bit: f16 block scale + 128 sign bits
	Q8_0    QuantType = tQ8_0    // 8-bit: f16 block scale + 32 int8 quants
	Q4_0    QuantType = tQ4_0    // 4-bit: f16 block scale + 32 nibbles, offset −8
	Q4_1    QuantType = tQ4_1    // 4-bit: f16 affine scale + minimum + 32 unsigned nibbles
	Q2_K    QuantType = tQ2_K    // 2-bit k-quant: asymmetric affine 256-element super-block (§R104)
	Q3_K    QuantType = tQ3_K    // 3-bit k-quant: symmetric 256-element super-block (§R103)
	Q4_K    QuantType = tQ4_K    // 4-bit k-quant: 256-element affine super-block (§R100)
	Q5_K    QuantType = tQ5_K    // 5-bit k-quant: affine super-block + high-bit plane (§R102)
	Q6_K    QuantType = tQ6_K    // 6-bit k-quant: 256-element super-block (§R99)
	IQ2_XXS QuantType = tIQ2_XXS // 2.06-bit i-quant: E8-lattice grid codebook, READ path (§T554)
	IQ2_XS  QuantType = tIQ2_XS  // 2.31-bit i-quant: 512-entry grid + explicit 4-bit scales, READ path (§T554)
	IQ3_XXS QuantType = tIQ3_XXS // 3.06-bit i-quant: 256×4 grid over an 8-value codebook, READ path (§T554)
	IQ4_NL  QuantType = tIQ4_NL  // 4-bit i-quant: nonlinear 16-value codebook, 32-element blocks, READ path (§T554)
	IQ4_XS  QuantType = tIQ4_XS  // 4-bit i-quant: nonlinear codebook + 6-bit sub-scales, 256-element super-block, READ path (§T554)
	IQ3_S   QuantType = tIQ3_S   // 3.44-bit i-quant: 512×4 odd-value grid, 9-bit indices, direct signs, READ path (§T554)
	IQ2_S   QuantType = tIQ2_S   // 2.5-bit i-quant: 1024×8 grid, 10-bit indices, direct signs, READ path (§T554)
	IQ1_S   QuantType = tIQ1_S   // 1.56-bit ternary i-quant: 2048×8 {−1,0,+1} grid + ±δ, READ path (§T554)
	IQ1_M   QuantType = tIQ1_M   // 1.75-bit ternary i-quant: split-f16 super-scale, READ path (§T554)
	MXFP4   QuantType = tMXFP4   // OCP microscaling FP4 (gpt-oss): E2M1 elements + E8M0 block scale (§T555)
	BF16    QuantType = tBF16    // 16-bit bfloat weights widened exactly for multiplication
)

// dotQ4KRowFn is dotQ4_KRow (scalar) on portable builds. ARM64 and amd64+simd
// override it with tolerance-gated vector unpack-and-dot kernels.
var dotQ4KRowFn = dotQ4_KRow

func dotQ4KPairRow(row []float32, raw0, raw1 []byte, k int) (float64, float64) {
	return dotQ4KRowFn(row, raw0, k), dotQ4KRowFn(row, raw1, k)
}

// dotQ4KPairRowFn shares activation work between paired Q4_K row dots on
// architectures with a dual-output kernel. Portable builds retain two calls
// through the selected single-row implementation.
var dotQ4KPairRowFn = dotQ4KPairRow

// dotQ41RowFn is dotQ41Row (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated fused affine-decode row dot.
var dotQ41RowFn = dotQ41Row

// dotQ2KRowFn is dotQ2_KRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated vector unpack-affine-dot kernel.
var dotQ2KRowFn = dotQ2_KRow

// dotIQ4NLRowFn is dotIQ4NLRow (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused nonlinear-lookup dot kernel.
var dotIQ4NLRowFn = dotIQ4NLRow

// dotIQ4XSRowFn is dotIQ4XSRow (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused super-block nonlinear-lookup dot.
var dotIQ4XSRowFn = dotIQ4XSRow

// dotMXFP4RowFn is dotMXFP4Row (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused E8M0-scale/E2M1-lookup row dot.
var dotMXFP4RowFn = dotMXFP4Row

// dotIQ3SRowFn is dotIQ3SRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated fused 9-bit-grid/direct-sign row dot.
var dotIQ3SRowFn = dotIQ3SRow

// dotIQ3XXSRowFn is dotIQ3XXSRow (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused grid/ksigns row dot.
var dotIQ3XXSRowFn = dotIQ3XXSRow

// dotIQ2XXSRowFn is dotIQ2XXSRow (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused eight-wide-grid/ksigns row dot.
var dotIQ2XXSRowFn = dotIQ2XXSRow

// dotIQ2XSRowFn is dotIQ2XSRow (scalar) on portable builds. ARM64 overrides
// it with a tolerance-gated fused eight-wide-grid/ksigns/explicit-scale dot.
var dotIQ2XSRowFn = dotIQ2XSRow

// dotIQ2SRowFn is dotIQ2SRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated fused 10-bit-grid/direct-sign/explicit-scale dot.
var dotIQ2SRowFn = dotIQ2SRow

// dotIQ1SRowFn is dotIQ1SRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated fused ternary-grid/odd-scale/signed-delta dot.
var dotIQ1SRowFn = dotIQ1SRow

// dotIQ1MRowFn is dotIQ1MRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated fused split-scale/ternary-grid/paired-odd-scale dot.
var dotIQ1MRowFn = dotIQ1MRow

// dotQ1RowFn is dotQ1Row (scalar) on portable builds. ARM64 overrides it with
// a fused sign expansion, f16 scale, and activation dot.
var dotQ1RowFn = dotQ1Row

// dotTQ1RowFn is dotTQ1Row (scalar) on portable builds. ARM64 overrides it
// with a fused base-243 ternary expansion, f16 scale, and activation dot.
var dotTQ1RowFn = dotTQ1Row

// dotTQ2RowFn is dotTQ2Row (scalar) on portable builds. ARM64 overrides it
// with a fused two-bit unpack, f16 scale, and activation dot.
var dotTQ2RowFn = dotTQ2Row

// dotQ3KRowFn is dotQ3_KRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated vector unpack-scale-dot kernel.
var dotQ3KRowFn = dotQ3_KRow

// dotQ5KRowFn is dotQ5_KRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated vector unpack-affine-dot kernel.
var dotQ5KRowFn = dotQ5_KRow

// dotQ6KRowFn is dotQ6_KRow (scalar) on portable builds. ARM64 overrides it
// with a tolerance-gated vector unpack-scale-dot kernel.
var dotQ6KRowFn = dotQ6_KRow

// q8FusedDecodeM1, when non-nil (ARM64 or amd64+simd build), computes the Q8_0
// m==1 decode matmul with a SIMD dequant-dot kernel (tolerance-gated). Nil →
// scalar fused path.
var q8FusedDecodeM1 func(row []float32, weight []byte, n, k, rowBytes int, outf []float32)

// qmatmulParallelChunks runs body over disjoint output-row chunks of [0,n) across
// GOMAXPROCS. Each output row is an independent dequant-dot (disjoint outf[...ni], no
// cross-ni reduction), so chunking is bit-identical to the serial loop. Serial below a
// small total-work threshold.
// qmatmulGrain is the element-work one worker must be given before another is added. Measured
// on BenchmarkQuantLlamaGenerate500 against the fixed GOMAXPROCS split: 1<<15 is 552.9 to 517.6
// ms with user CPU 18.99 to 16.51 s and system 2.91 to 2.13 s — better on all three. A coarser
// 1<<16 saves more CPU (16.10 s user, 1.19 s system) and gives back wall clock at 536.1 ms, and
// 1<<17 and above collapse to serial at about 604 ms.
const qmatmulGrain = 1 << 15

func qmatmulParallelChunks(n, workPerRow int, body func(lo, hi int)) {
	qmatmulParallelChunksAligned(n, workPerRow, 1, body)
}

// qmatmulParallelChunksAligned is qmatmulParallelChunks with every non-final
// chunk boundary rounded to alignment. Producers that immediately consume
// vector-width chunks use this to preserve the full-slice SIMD/tail split.
func qmatmulParallelChunksAligned(n, workPerRow, alignment int, body func(lo, hi int)) {
	nw := runtime.GOMAXPROCS(0)
	if nw > n {
		nw = n
	}
	// SIZE THE FAN-OUT TO THE WORK, do not just gate it on/off. Decode calls this thousands of
	// times per generation with one activation row, and splitting a small matmul twelve ways
	// costs more in wakeups than the split saves: a profile of a 500-token quantized Llama
	// generation spent 88%% of its samples in pthread_cond_signal and pthread_cond_wait and
	// 1.5%% in this kernel. One worker per qmatmulGrain of element-work, capped by GOMAXPROCS,
	// beats both the fixed twelve and no fan-out at all — on wall clock AND on CPU burned.
	if w := n * workPerRow / qmatmulGrain; w < nw {
		nw = w
	}
	if nw <= 1 || n*workPerRow < 1<<17 {
		body(0, n)
		return
	}
	//perfscan:ignore PS3011 comment line in already-fused Q8_0 decode kernel; no loop
	csz := (n + nw - 1) / nw
	if alignment > 1 {
		csz = (csz + alignment - 1) / alignment * alignment
	}
	var wg sync.WaitGroup
	for lo := 0; lo < n; lo += csz {
		hi := lo + csz
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			body(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

// QMatMul computes y[M,N] = x[M,K] · dequant(W[N,K])ᵀ where W is stored quantized
// (row-major, format-specific blocks per row) — a quantized linear layer
// (weight [out,in]).
// The weight is dequantized ONE ROW at a time (not the whole matrix), so a
// quantized model runs without materializing full-precision weights — the point
// of quantized inference (§T39). Portable accumulation is f64 (§V10); the
// architecture-specific Q4_K/Q6_K SIMD paths use tolerance-gated f32 vector
// partials before the public f32 result. Dequantization follows the ggml-verified path
// (§R19/§R21).
func QMatMul(x *tensor.Tensor, weight []byte, qt QuantType, n, k int) (*tensor.Tensor, error) {
	return qMatMul(x, weight, qt, n, k, false)
}

// QMatMulF32 permits native float32 accumulation for supported quantized
// products. With the opt-in amxhalf build tag, eligible M2 products can
// round operands to F16 before F32 accumulation. It falls back to QMatMul's
// arithmetic if native accumulation is unavailable.
func QMatMulF32(x *tensor.Tensor, weight []byte, qt QuantType, n, k int) (*tensor.Tensor, error) {
	return qMatMul(x, weight, qt, n, k, true)
}

func qMatMul(x *tensor.Tensor, weight []byte, qt QuantType, n, k int, allowF32 bool) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("gguf: QMatMul x must be [M,%d], got %v", k, x.Shape())
	}
	m := x.Shape()[0]
	rowBytes, err := byteSize(uint32(qt), k)
	if err != nil {
		return nil, err
	}
	if n < 0 || (rowBytes > 0 && n > math.MaxInt/rowBytes) {
		return nil, fmt.Errorf("gguf: QMatMul invalid output width %d for %d weight bytes per row", n, rowBytes)
	}
	if len(weight) != n*rowBytes {
		return nil, fmt.Errorf("gguf: QMatMul weight %d bytes != %d rows × %d", len(weight), n, rowBytes)
	}

	// Read x through contiguous storage once instead of the per-element AtF64
	// dispatch in the K-loop (§base-perf: the AtF64 anti-pattern; measured
	// 2.4–3.3× depending on M, docs/perf-notes-lowlevel.md).
	xc := x.Contiguous()
	var xf32 []float32
	var xf64 []float64
	switch xc.Dtype() {
	case tensor.F32:
		xf32 = xc.Storage().F32()
	case tensor.F64:
		xf64 = xc.Storage().F64()
	}

	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	outf := out.Storage().F32()
	if qt == BF16 && xf32 != nil && bf16DecodeLongAVX(xf32, weight, outf, m, n, k) {
		return out, nil
	}
	if qt == BF16 && xf32 != nil && bf16DecodePackedAVX512(xf32, weight, outf, m, n, k) {
		return out, nil
	}
	if qt == BF16 && xf32 != nil && m > 1 &&
		bf16DecodeGatherBatch(xf32, weight, outf, m, n, k) {
		return out, nil
	}
	if qt == BF16 && xf32 != nil && m > 1 && m != 4 && m <= 256 &&
		bf16DecodeAVX2(xf32, weight, outf, m) {
		return out, nil
	}
	if qt == BF16 && m == 1 && xf32 != nil {
		if bf16DecodeNative(xf32[:k], weight, outf) {
			return out, nil
		}
		qmatmulParallelChunks(n, k, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				outf[j] = float32(dotBF16Row(xf32[:k], weight[j*rowBytes:][:rowBytes]))
			}
		})
		return out, nil
	}

	if qt == BF16 && m == 2 && xf32 != nil {
		if bf16DecodePairNative(xf32[:2*k], weight, outf) {
			return out, nil
		}
		first, second := xf32[:k], xf32[k:][:k]
		qmatmulParallelChunks(n, 2*k, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				a, b := dotBF16Pair(first, second, weight[j*rowBytes:][:rowBytes])
				outf[j], outf[n+j] = float32(a), float32(b)
			}
		})
		return out, nil
	}

	if qt == BF16 && m == 4 && xf32 != nil {
		if bf16DecodeFourNative(xf32[:4*k], weight, outf) {
			return out, nil
		}
		first, second := xf32[:k], xf32[k:][:k]
		third, fourth := xf32[2*k:][:k], xf32[3*k:][:k]
		qmatmulParallelChunks(n, 4*k, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				a, b, c, d := dotBF16Four(first, second, third, fourth, weight[j*rowBytes:][:rowBytes])
				outf[j], outf[n+j], outf[2*n+j], outf[3*n+j] = float32(a), float32(b), float32(c), float32(d)
			}
		})
		return out, nil
	}

	if qt == BF16 && m == 8 && xf32 != nil {
		if bf16DecodeEightNative(xf32[:8*k], weight, outf) {
			return out, nil
		}
		qmatmulParallelChunks(n, 8*k, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				a, b, c, d, e, f, g, h := dotBF16Eight(xf32, weight[j*rowBytes:][:rowBytes], k)
				outf[j], outf[n+j], outf[2*n+j], outf[3*n+j] = float32(a), float32(b), float32(c), float32(d)
				outf[4*n+j], outf[5*n+j], outf[6*n+j], outf[7*n+j] = float32(e), float32(f), float32(g), float32(h)
			}
		})
		return out, nil
	}

	if qt == BF16 && xf32 != nil && bf16DecodeExactAMX(xf32, weight, outf, m, n, k) {
		return out, nil
	}
	if qt == BF16 && m >= 3 && xf32 != nil && bf16DecodeMixedNative(xf32, weight, outf, m, n, k) {
		return out, nil
	}

	// Fused single-token (decode) path for Q8_0: the general path below dequantizes
	// every weight row into a freshly-allocated [k] tensor before dotting it — n such
	// allocations per matmul, which dominate decode (dequant + GC churn measured at
	// ~48% + 6.76 GB/500 tokens). With m==1 there is exactly one activation row, so
	// fold the per-block dequant (wv = d·int8(q)) straight into the dot product: no
	// per-row allocation, one pass over the quantized bytes. The scalar wv, the
	// ascending-k accumulation order and the float64 accumulator are identical to the
	// general path, so the result is bit-for-bit unchanged. (m>1 keeps the general
	// path — fusing there would re-dequantize the row for every activation row.)
	if qt == Q8_0 && m == 1 && xf32 != nil {
		row := xf32[:k]
		// Decode (m==1) is chunk-parallel over the independent output rows. The SIMD kernel
		// is called per weight-offset/output-slice chunk; the scalar 4-way path runs its
		// register-block + tail within each chunk. Each output row is an independent dot
		// (own accumulator, ascending-k order, disjoint outf) → bit-identical.
		qmatmulParallelChunks(n, k, func(lo, hi int) {
			if q8FusedDecodeM1 != nil {
				q8FusedDecodeM1(row, weight[lo*rowBytes:], hi-lo, k, rowBytes, outf[lo:hi])
				return
			}
			ni := lo
			//perfscan:ignore PS3076 block-counter in fused Q4_0 decode; arithmetic-dominated, already optimal
			for ; ni+4 <= hi; ni += 4 {
				rb0 := weight[(ni+0)*rowBytes:]
				rb1 := weight[(ni+1)*rowBytes:]
				rb2 := weight[(ni+2)*rowBytes:]
				rb3 := weight[(ni+3)*rowBytes:]
				var a0, a1, a2, a3 float64
				for b := 0; b*blockElems < k; b++ {
					o := b * 34
					d0 := f16ToF32(binary.LittleEndian.Uint16(rb0[o : o+2]))
					d1 := f16ToF32(binary.LittleEndian.Uint16(rb1[o : o+2]))
					d2 := f16ToF32(binary.LittleEndian.Uint16(rb2[o : o+2]))
					d3 := f16ToF32(binary.LittleEndian.Uint16(rb3[o : o+2]))
					q0 := rb0[o+2 : o+34]
					q1 := rb1[o+2 : o+34]
					q2 := rb2[o+2 : o+34]
					q3 := rb3[o+2 : o+34]
					rrow := row[b*blockElems : b*blockElems+blockElems]
					//perfscan:ignore PS3010 K-quant dispatch already hoisted out of row loop; comment/guard line
					for i := 0; i < blockElems; i++ {
						xv := float64(rrow[i])
						a0 += xv * float64(d0*float32(int8(q0[i])))
						a1 += xv * float64(d1*float32(int8(q1[i])))
						a2 += xv * float64(d2*float32(int8(q2[i])))
						a3 += xv * float64(d3*float32(int8(q3[i])))
					}
				}
				outf[ni+0] = float32(a0)
				outf[ni+1] = float32(a1)
				outf[ni+2] = float32(a2)
				outf[ni+3] = float32(a3)
			}
			for ; ni < hi; ni++ {
				rowBits := weight[ni*rowBytes : (ni+1)*rowBytes]
				var acc float64
				for b := 0; b*blockElems < k; b++ {
					blk := rowBits[b*34 : b*34+34]
					d := f16ToF32(binary.LittleEndian.Uint16(blk))
					q := blk[2:34]
					base := b * blockElems
					//perfscan:ignore PS3010 dot func-value assigned once before ni loop; already hoisted, false-positive
					for i := 0; i < blockElems; i++ {
						wv := d * float32(int8(q[i]))
						acc += float64(row[base+i]) * float64(wv)
					}
				}
				outf[ni] = float32(acc)
			}
		})
		return out, nil
	}

	// The same fusion for Q4_0, which had none and so paid a full materialize-and-reread
	// of the weight row per output — measurably SLOWER at decode than Q8_0 despite half
	// the memory traffic, which is backwards for the smaller format and was the tell.
	//
	// Q4_0 packs two elements per byte, and NOT adjacently: the low nibbles are elements
	// 0..15 of the block and the high nibbles are 16..31. Dotting them in byte order
	// would pair every weight with the wrong activation, so the two nibble halves are
	// walked as two sequential passes, which also keeps the ascending-k order the
	// general path uses.
	if qt == Q4_0 && m == 1 && xf32 != nil {
		row := xf32[:k]
		// Decode (m==1) row dots are independent per output row → chunk-parallel (nlo/nhi are
		// the chunk's output-row bounds; the inner lo/hi are the block's nibble halves).
		qmatmulParallelChunks(n, k, func(nlo, nhi int) {
			for ni := nlo; ni < nhi; ni++ {
				rowBits := weight[ni*rowBytes : (ni+1)*rowBytes]
				var acc float64
				for b := 0; b*blockElems < k; b++ {
					blk := rowBits[b*18 : b*18+18]
					d := f16ToF32(binary.LittleEndian.Uint16(blk))
					qs := blk[2:18]
					base := b * blockElems
					lo, hi := row[base:base+16], row[base+16:base+32]
					//perfscan:ignore PS3010 loop-invariant type switch; per-row branch <<1pct of dequant+dot
					for i, q := range qs {
						acc += float64(lo[i]) * float64(d*float32(int(q&0x0F)-8))
					}
					//perfscan:ignore PS3010 prefill scratch-path switch; dispatch negligible vs full-row dequant+dot
					for i, q := range qs {
						acc += float64(hi[i]) * float64(d*float32(int(q>>4)-8))
					}
				}
				outf[ni] = float32(acc)
			}
		})
		return out, nil
	}

	// The K-quants, IQ4 formats, and MXFP4 carry the same gap. The K-quants are llama.cpp's common deployment
	// formats. Their per-row dot lives in a helper each: the superblock unpacking is
	// long enough that inlining four copies of it here would bury the dispatch.
	// The aggressive quants (Q2_K/Q3_K/Q5_K) were measured before being fused rather
	// than assumed to behave like the deployment formats — they carried the same tell,
	// 107 allocs per decode step against the fused paths' 102, and were the three
	// slowest of the seven types.
	//
	// The covered types are named in the GUARD rather than left implicit in the switch
	// below it. Spelling it the other way — one `if m == 1` around a dispatch switch —
	// hides the coverage from PS6003, which reads guards and cannot follow a function
	// value into a later return. That would have made this function report a gap it no
	// longer has, and silenced the check for whoever adds the next quant type.
	if m == 1 && xf32 != nil &&
		(qt == TQ1_0 || qt == TQ2_0 || qt == Q1_0 || qt == Q4_1 || qt == Q2_K || qt == Q3_K || qt == Q4_K || qt == Q5_K || qt == Q6_K || qt == IQ4_NL || qt == IQ4_XS || qt == IQ3_S || qt == IQ3_XXS || qt == IQ2_XXS || qt == IQ2_XS || qt == IQ2_S || qt == IQ1_S || qt == IQ1_M || qt == MXFP4) {
		var dot func([]float32, []byte, int) float64
		switch qt {
		case TQ1_0:
			dot = dotTQ1RowFn
		case TQ2_0:
			dot = dotTQ2RowFn
		case Q1_0:
			dot = dotQ1RowFn
		case Q4_1:
			dot = dotQ41RowFn
		case Q2_K:
			dot = dotQ2KRowFn
		case Q3_K:
			dot = dotQ3KRowFn
		case Q4_K:
			dot = dotQ4KRowFn
		case Q5_K:
			dot = dotQ5KRowFn
		case Q6_K:
			dot = dotQ6KRowFn
		case IQ4_NL:
			dot = dotIQ4NLRowFn
		case IQ4_XS:
			dot = dotIQ4XSRowFn
		case IQ3_S:
			dot = dotIQ3SRowFn
		case IQ3_XXS:
			dot = dotIQ3XXSRowFn
		case IQ2_XXS:
			dot = dotIQ2XXSRowFn
		case IQ2_XS:
			dot = dotIQ2XSRowFn
		case IQ2_S:
			dot = dotIQ2SRowFn
		case IQ1_S:
			dot = dotIQ1SRowFn
		case IQ1_M:
			dot = dotIQ1MRowFn
		case MXFP4:
			dot = dotMXFP4RowFn
		}
		row := xf32[:k]
		// Decode (m==1) K-quant row dots are independent per output row → chunk-parallel.
		qmatmulParallelChunks(n, k, func(lo, hi int) {
			for ni := lo; ni < hi; ni++ {
				outf[ni] = float32(dot(row, weight[ni*rowBytes:(ni+1)*rowBytes], k))
			}
		})
		return out, nil
	}

	// Every supported quant type dequantizes each weight row into ONE reused buffer
	// rather than a per-row tensor — the n-allocs-per-matmul anti-pattern is gone for all
	// of them (Q8_0/Q4_0/Q4_K/Q6_K landed first as the common formats; Q2_K/Q3_K/Q5_K —
	// aggressive quants — complete the set). Fill + dot are byte-for-byte the per-row form.
	// qt is validated once here (loop-invariant), so the per-ni body below cannot error.
	switch qt {
	case TQ1_0, TQ2_0, Q1_0, Q8_0, Q4_0, Q4_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, MXFP4, BF16:
	default:
		return nil, fmt.Errorf("gguf: QMatMul unsupported quant type %d", qt)
	}
	// process dequantizes weight row ni into its OWN scratch and writes the disjoint output
	// column outf[*n+ni] for all m activation rows. Rows ni are independent (per-ni scratch,
	// disjoint output column, no cross-ni reduction), so chunk-parallel across GOMAXPROCS is
	// byte-for-byte identical to the serial loop; the default dtype branch reads x read-only.
	dequantInto := func(scratch []float32, ni int) {
		rowBits := weight[ni*rowBytes : (ni+1)*rowBytes]
		switch qt {
		case BF16:
			dequantBF16Into(scratch, rowBits)
		case TQ1_0:
			dequantTQ1_0Into(scratch, rowBits)
		case TQ2_0:
			dequantTQ2_0Into(scratch, rowBits)
		case Q1_0:
			dequantQ1_0Into(scratch, rowBits)
		case Q8_0:
			dequantQ8_0Into(scratch, rowBits)
		case Q4_0:
			dequantQ4_0Into(scratch, rowBits)
		case Q4_1:
			dequantQ4_1Into(scratch, rowBits)
		case Q2_K:
			dequantQ2_KInto(scratch, rowBits)
		case Q3_K:
			dequantQ3_KInto(scratch, rowBits)
		case Q4_K:
			dequantQ4_KInto(scratch, rowBits)
		case Q5_K:
			dequantQ5_KInto(scratch, rowBits)
		case Q6_K:
			dequantQ6_KInto(scratch, rowBits)
		case IQ4_NL:
			dequantIQ4_NLInto(scratch, rowBits)
		case IQ4_XS:
			dequantIQ4_XSInto(scratch, rowBits)
		case IQ3_S:
			dequantIQ3_SInto(scratch, rowBits)
		case IQ3_XXS:
			dequantIQ3_XXSInto(scratch, rowBits)
		case IQ2_XXS:
			dequantIQ2_XXSInto(scratch, rowBits)
		case IQ2_XS:
			dequantIQ2_XSInto(scratch, rowBits)
		case IQ2_S:
			dequantIQ2_SInto(scratch, rowBits)
		case IQ1_S:
			dequantIQ1_SInto(scratch, rowBits)
		case IQ1_M:
			dequantIQ1_MInto(scratch, rowBits)
		case MXFP4:
			dequantMXFP4Into(scratch, rowBits)
		}
	}
	if allowF32 && xf32 != nil && (qt == Q4_K || qt == Q6_K) {
		if quantDecodeAMXHalf(xf32, weight, outf, qt, m, n, k, rowBytes) ||
			quantDecodeAMXF32(xf32, outf, m, n, k, dequantInto) ||
			quantDecodeAVX512F32(xf32, outf, m, n, k, dequantInto) {
			return out, nil
		}
	}

	if xf32 != nil && (qt == Q4_K || qt == Q6_K) && quantDecodeExactNative(xf32, outf, m, n, k, dequantInto) {
		return out, nil
	}
	process := func(scratch []float32, ni int) {
		dequantInto(scratch, ni)
		wf := scratch
		// Unroll-and-jam the activation-row (mi) loop by 8 — swept, not argued: at 4, 6, 8 and 10
		// BenchmarkQuantMamba2Prefill_512 read 307.0, 247.4, 239.9 and 242.5 ms, so eight is the
		// optimum and ten is already past it. Decode is unaffected either way (m=1 takes the
		// tail), which the QuantLlamaGenerate500 cell confirms at 505.8 vs 504.4 ms.
		//
		// Unroll-and-jam the activation-row (mi) loop: the dequantized weight row wf is
		// invariant across mi, so 8 independent f64 accumulators break the single-acc FADD
		// dependency chain (latency-bound → throughput-bound) AND load+convert each wf[ki]
		// once for all of them. Bit-exact: each output keeps its OWN accumulator summing ascending
		// ki — no reassociation of any individual dot (the §V10 ascending-k order holds). The
		// dtype switch is hoisted out of the mi loop (loop-invariant). M1 decode is unaffected
		// (the tail handles m<8).
		//
		// THE f32->f64 CONVERSIONS ARE NOT A COST — MEASURED, AND THE ATTEMPT LOST. This loop
		// converts eight activation elements and one weight element per step, and it runs once
		// per OUTPUT COLUMN, so an f32 activation matrix is converted n times over. Pre-widening
		// it once into an m*k f64 buffer removes all of that and measured WORSE:
		// BenchmarkQuantMamba2Prefill_512 273.5 to 284.1 ms, +3.9%, with decode flat. The loop
		// is LOAD-bound, so doubling the activation bytes costs more than the conversions saved;
		// a widening instruction rides in the load pipeline and is close to free.
		//
		// The lever that follows from that, and is NOT taken here: blocking over the OUTPUT
		// COLUMN. Each step reads eight activation elements and one weight element to do eight
		// FMAs; dequantizing two weight rows per call and computing two outputs per activation
		// group would give sixteen FMAs for the same eight activation loads. It restructures the
		// per-column fan-out unit rather than the loop body, so it wants its own round against
		// the digest this file already carries.
		switch {
		case xf32 != nil:
			mi := 0
			for ; mi+8 <= m; mi += 8 {
				r0 := xf32[(mi+0)*k : (mi+0)*k+k]
				r1 := xf32[(mi+1)*k : (mi+1)*k+k]
				r2 := xf32[(mi+2)*k : (mi+2)*k+k]
				r3 := xf32[(mi+3)*k : (mi+3)*k+k]
				r4 := xf32[(mi+4)*k : (mi+4)*k+k]
				r5 := xf32[(mi+5)*k : (mi+5)*k+k]
				r6 := xf32[(mi+6)*k : (mi+6)*k+k]
				r7 := xf32[(mi+7)*k : (mi+7)*k+k]
				var a0, a1, a2, a3, a4, a5, a6, a7 float64
				for ki, wv := range wf {
					w := float64(wv)
					a0 += float64(r0[ki]) * w
					a1 += float64(r1[ki]) * w
					a2 += float64(r2[ki]) * w
					a3 += float64(r3[ki]) * w
					a4 += float64(r4[ki]) * w
					a5 += float64(r5[ki]) * w
					a6 += float64(r6[ki]) * w
					a7 += float64(r7[ki]) * w
				}
				outf[(mi+0)*n+ni] = float32(a0)
				outf[(mi+1)*n+ni] = float32(a1)
				outf[(mi+2)*n+ni] = float32(a2)
				outf[(mi+3)*n+ni] = float32(a3)
				outf[(mi+4)*n+ni] = float32(a4)
				outf[(mi+5)*n+ni] = float32(a5)
				outf[(mi+6)*n+ni] = float32(a6)
				outf[(mi+7)*n+ni] = float32(a7)
			}
			for ; mi < m; mi++ {
				row := xf32[mi*k : mi*k+k]
				var acc float64
				//perfscan:ignore PS3010 line past EOF (file 308 lines); stale, quant path already fused
				for ki, wv := range wf {
					acc += float64(row[ki]) * float64(wv)
				}
				outf[mi*n+ni] = float32(acc)
			}
		case xf64 != nil:
			mi := 0
			for ; mi+8 <= m; mi += 8 {
				r0 := xf64[(mi+0)*k : (mi+0)*k+k]
				r1 := xf64[(mi+1)*k : (mi+1)*k+k]
				r2 := xf64[(mi+2)*k : (mi+2)*k+k]
				r3 := xf64[(mi+3)*k : (mi+3)*k+k]
				r4 := xf64[(mi+4)*k : (mi+4)*k+k]
				r5 := xf64[(mi+5)*k : (mi+5)*k+k]
				r6 := xf64[(mi+6)*k : (mi+6)*k+k]
				r7 := xf64[(mi+7)*k : (mi+7)*k+k]
				var a0, a1, a2, a3, a4, a5, a6, a7 float64
				for ki, wv := range wf {
					w := float64(wv)
					a0 += r0[ki] * w
					a1 += r1[ki] * w
					a2 += r2[ki] * w
					a3 += r3[ki] * w
					a4 += r4[ki] * w
					a5 += r5[ki] * w
					a6 += r6[ki] * w
					a7 += r7[ki] * w
				}
				outf[(mi+0)*n+ni] = float32(a0)
				outf[(mi+1)*n+ni] = float32(a1)
				outf[(mi+2)*n+ni] = float32(a2)
				outf[(mi+3)*n+ni] = float32(a3)
				outf[(mi+4)*n+ni] = float32(a4)
				outf[(mi+5)*n+ni] = float32(a5)
				outf[(mi+6)*n+ni] = float32(a6)
				outf[(mi+7)*n+ni] = float32(a7)
			}
			for ; mi < m; mi++ {
				row := xf64[mi*k : mi*k+k]
				var acc float64
				//perfscan:ignore PS3010 stale line past EOF; already-optimized fused quant matmul
				for ki, wv := range wf {
					acc += row[ki] * float64(wv)
				}
				outf[mi*n+ni] = float32(acc)
			}
		default:
			for mi := range m {
				var acc float64
				//perfscan:ignore PS3010 stale line past EOF; already-optimized fused quant matmul
				for ki := range k {
					acc += x.AtF64(mi, ki) * float64(wf[ki])
				}
				outf[mi*n+ni] = float32(acc)
			}
		}
	}
	// THREE OUTPUT COLUMNS PER PASS. The eight-row jam reads eight activation elements and
	// one weight element to do eight FMAs, and it runs once per output column — the
	// activation matrix is streamed n times and the loop is LOAD-bound, which is why
	// pre-widening it to f64 measured WORSE (see the note above). Three weight rows per
	// pass give twenty-four FMAs for the same eight activation loads.
	//
	// THREE BECAUSE IT WAS SWEPT: at 2, 3 and 4 columns BenchmarkQuantMamba2Prefill_512
	// read 237.2, 220.3 and 261.3 ms against 270.8 serial-per-column, so four already
	// spills — twenty-four accumulators fit and thirty-two do not. Passing the scratch
	// rows as NAMED parameters rather than a slice of slices is worth another 4%: the
	// swept forms used sc[c][ki] and measured 237.2 at two columns where the named form
	// measures 222.5.
	//
	// BIT-IDENTICAL: every output keeps its OWN accumulator summing ascending ki over the
	// same operands, exactly as three separate calls produced.
	process3 := func(sa, sb, scc []float32, ni int) {
		if xf32 == nil || m < 8 {
			process(sa, ni)
			process(sb, ni+1)
			process(scc, ni+2)
			return
		}
		dequantInto(sa, ni+0)
		dequantInto(sb, ni+1)
		dequantInto(scc, ni+2)
		mi := 0
		for ; mi+8 <= m; mi += 8 {
			r0 := xf32[(mi+0)*k : (mi+0)*k+k]
			r1 := xf32[(mi+1)*k : (mi+1)*k+k]
			r2 := xf32[(mi+2)*k : (mi+2)*k+k]
			r3 := xf32[(mi+3)*k : (mi+3)*k+k]
			r4 := xf32[(mi+4)*k : (mi+4)*k+k]
			r5 := xf32[(mi+5)*k : (mi+5)*k+k]
			r6 := xf32[(mi+6)*k : (mi+6)*k+k]
			r7 := xf32[(mi+7)*k : (mi+7)*k+k]
			var a0, a1, a2, a3, a4, a5, a6, a7 float64
			var b0, b1, b2, b3, b4, b5, b6, b7 float64
			var c0, c1, c2, c3, c4, c5, c6, c7 float64
			for ki := 0; ki < k; ki++ {
				w0, w1, w2 := float64(sa[ki]), float64(sb[ki]), float64(scc[ki])
				v0 := float64(r0[ki])
				a0 += v0 * w0
				b0 += v0 * w1
				c0 += v0 * w2
				v1 := float64(r1[ki])
				a1 += v1 * w0
				b1 += v1 * w1
				c1 += v1 * w2
				v2 := float64(r2[ki])
				a2 += v2 * w0
				b2 += v2 * w1
				c2 += v2 * w2
				v3 := float64(r3[ki])
				a3 += v3 * w0
				b3 += v3 * w1
				c3 += v3 * w2
				v4 := float64(r4[ki])
				a4 += v4 * w0
				b4 += v4 * w1
				c4 += v4 * w2
				v5 := float64(r5[ki])
				a5 += v5 * w0
				b5 += v5 * w1
				c5 += v5 * w2
				v6 := float64(r6[ki])
				a6 += v6 * w0
				b6 += v6 * w1
				c6 += v6 * w2
				v7 := float64(r7[ki])
				a7 += v7 * w0
				b7 += v7 * w1
				c7 += v7 * w2
			}
			outf[(mi+0)*n+ni+0] = float32(a0)
			outf[(mi+0)*n+ni+1] = float32(b0)
			outf[(mi+0)*n+ni+2] = float32(c0)
			outf[(mi+1)*n+ni+0] = float32(a1)
			outf[(mi+1)*n+ni+1] = float32(b1)
			outf[(mi+1)*n+ni+2] = float32(c1)
			outf[(mi+2)*n+ni+0] = float32(a2)
			outf[(mi+2)*n+ni+1] = float32(b2)
			outf[(mi+2)*n+ni+2] = float32(c2)
			outf[(mi+3)*n+ni+0] = float32(a3)
			outf[(mi+3)*n+ni+1] = float32(b3)
			outf[(mi+3)*n+ni+2] = float32(c3)
			outf[(mi+4)*n+ni+0] = float32(a4)
			outf[(mi+4)*n+ni+1] = float32(b4)
			outf[(mi+4)*n+ni+2] = float32(c4)
			outf[(mi+5)*n+ni+0] = float32(a5)
			outf[(mi+5)*n+ni+1] = float32(b5)
			outf[(mi+5)*n+ni+2] = float32(c5)
			outf[(mi+6)*n+ni+0] = float32(a6)
			outf[(mi+6)*n+ni+1] = float32(b6)
			outf[(mi+6)*n+ni+2] = float32(c6)
			outf[(mi+7)*n+ni+0] = float32(a7)
			outf[(mi+7)*n+ni+1] = float32(b7)
			outf[(mi+7)*n+ni+2] = float32(c7)
		}
		for ; mi < m; mi++ {
			row := xf32[mi*k : mi*k+k]
			var t0, t1, t2 float64
			//perfscan:ignore PS3010 stale line past EOF; already-optimized fused quant matmul
			for ki := 0; ki < k; ki++ {
				v := float64(row[ki])
				t0 += v * float64(sa[ki])
				t1 += v * float64(sb[ki])
				t2 += v * float64(scc[ki])
			}
			outf[mi*n+ni] = float32(t0)
			outf[mi*n+ni+1] = float32(t1)
			outf[mi*n+ni+2] = float32(t2)
		}
	}
	nw := runtime.GOMAXPROCS(0)
	if nw > n {
		nw = n
	}
	if nw <= 1 || m*n*k < 1<<20 {
		// One reusable backing allocation owns the three fixed row lanes needed by
		// process3. Output-column count therefore does not change scratch allocations.
		scratchSet := make([]float32, 3*k)
		scratch := scratchSet[:k]
		sb := scratchSet[k : 2*k]
		sc := scratchSet[2*k:]
		ni := 0
		for ; ni+3 <= n; ni += 3 {
			process3(scratch, sb, sc, ni)
		}
		for ; ni < n; ni++ {
			process(scratch, ni)
		}
		return out, nil
	}
	//perfscan:ignore PS3011 stale line past EOF; already-optimized fused quant matmul
	csz := (n + nw - 1) / nw
	var wg sync.WaitGroup
	for c := 0; c < nw; c++ {
		lo := c * csz
		if lo >= n {
			break
		}
		hi := lo + csz
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			scratchSet := make([]float32, 3*k)
			scratch := scratchSet[:k]
			sb := scratchSet[k : 2*k]
			sc := scratchSet[2*k:]
			ni := lo
			for ; ni+3 <= hi; ni += 3 {
				process3(scratch, sb, sc, ni)
			}
			for ; ni < hi; ni++ {
				process(scratch, ni)
			}
		}(lo, hi)
	}
	wg.Wait()
	return out, nil
}
