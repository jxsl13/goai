package cpu

import (
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// Optimized GEMM (§T12). C[M,N] = A[M,K]·B[K,N] on raw contiguous slices using
// the ikj loop order: for fixed (i,j) the k updates run 0..K-1 in the same order
// as the reference, so the result is bit-identical to backend/ref (§V3, §V11
// tol 0) — no summation reorder. ikj also gives row-wise access to B and C (the
// inner j-loop is a vectorizable SAXPY) and parallelizes cleanly over disjoint C
// row-bands. f32 accumulates in an f64 scratch matrix, narrowing once (§V10).
//
// §T74/§B28: BLIS-style kc×nc cache blocking with a packed B-panel was built and
// measured against this kernel on the arm64 (Apple M-series) host and DISCARDED —
// it tied on f64-512, regressed f32-1024 (~-9%), and its one marginal f64-1024
// median (~12%) sat inside the run-to-run noise while costing ~40% more memory.
// The M-series memory subsystem already feeds this streaming kernel near-optimally,
// so panel packing is net overhead here. The real remaining headroom is wider-FMA
// SIMD, which is host-blocked on arm64 (cf §T11b/§B13). Resume blocking only on a
// host whose cache hierarchy actually bottlenecks the unblocked stream (large-cache
// x86 server), re-measuring before merge.
//
// Update (amd64/Zen 3, this branch): that re-measurement happened. On a Ryzen
// 5700G the unblocked stream DOES bottleneck once the k×n B panel outgrows L2
// (512×2048×2048 f32 ran at ~half the 1024³ rate), and packing-free COLUMN
// blocking (j-splits sized to ~256 KiB of B per block, no packed buffer, no
// extra memory) recovered it: f32 +88%, f64 +60% on that shape, squares
// neutral, numerics untouched. Lives in gemm_simd.go (amd64+simd only); the
// portable scalar kernels below stay unblocked per the arm64 result.

// matContiguous materializes strided matrices in disjoint row bands. A
// contiguous view keeps its original storage offset.
func matContiguous(t *tensor.Tensor) *tensor.Tensor {
	if t.IsContiguous() {
		return t
	}
	if t.Ndim() != 2 || t.Numel() == 0 {
		return t.Contiguous()
	}
	rows, cols := t.Shape()[0], t.Shape()[1]
	out := tensor.NewOn(t.Device(), t.Dtype(), t.Shape())
	switch t.Dtype() {
	case tensor.F32:
		gatherMatrixRows(out.Storage().F32(), t.Storage().F32(), rows, cols, t.Strides()[0], t.Strides()[1], t.Offset())
	case tensor.F64:
		gatherMatrixRows(out.Storage().F64(), t.Storage().F64(), rows, cols, t.Strides()[0], t.Strides()[1], t.Offset())
	default:
		return t.Contiguous()
	}
	return out
}

func gatherMatrixRows[T float32 | float64](dst, src []T, rows, cols, s0, s1, off int) {
	parallelWork(rows, cols, func(lo, hi int) {
		if s1 == 1 {
			for i := lo; i < hi; i++ {
				copy(dst[i*cols:(i+1)*cols], src[off+i*s0:off+i*s0+cols])
			}
			return
		}
		strided.GatherMatrix(dst[lo*cols:hi*cols], src, hi-lo, cols, cols, s0, s1, off+lo*s0)
	})
}

// matmulInlineWork gates the F64 matmul's serial fast path: below this m·k·n it runs on
// the caller (see matmulKernel). Tuned above a training step's tiny layers (~1.3e5) and
// well below the isolated-throughput matmuls that still need the pool.
//
//perfscan:ignore PS6023 matmulInlineWork const declaration, tuning constant not a loop
const matmulInlineWork = 1 << 18

func matmulKernel(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	m, k, n, err := hostmatmul.Dimensions(backend.CPU.String(), in)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(ctx.Device(), in[0].Dtype(), tensor.Shape{m, n})
	if err := matmulInto(in[0], in[1], out, m, k, n, false); err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

func matmulIntoKernel(_ *backend.Context, in, outputs []*tensor.Tensor, _ backend.Attrs) error {
	m, k, n, err := hostmatmul.Dimensions(backend.CPU.String(), in)
	if err != nil {
		return err
	}
	out, err := hostmatmul.Destination(backend.CPU.String(), in, outputs, m, n)
	if err != nil {
		return err
	}
	return matmulInto(in[0], in[1], out, m, k, n, true)
}

var gemmF64AMX func(a, b, out *tensor.Tensor, m, k, n int) bool

func matmulInto(a, b, out *tensor.Tensor, m, k, n int, reuseOutput bool) error {
	// Native and vector kernels can take the address of the first input
	// element. An empty contraction has no inputs to read.
	if m == 0 || n == 0 {
		return nil
	}
	if k == 0 {
		if reuseOutput {
			switch out.Dtype() {
			case tensor.F32:
				clear(out.Storage().F32()[:m*n])
			case tensor.F16, tensor.BF16:
				clear(out.Storage().U16()[:m*n])
			case tensor.F64:
				clear(out.Storage().F64()[:m*n])
			default:
				return fmt.Errorf("cpu: unsupported dtype %v", out.Dtype())
			}
		}
		return nil
	}
	if a.Dtype().IsFloat16() {
		halfMatMul(a, b, out, m, k, n)
		return nil
	}
	if (n == 2 || n == 4) && matmulDenseNarrow(a, b, out, m, k, n) {
		return nil
	}
	if (k == 2 || k == 4) && matmulShortTransposedRight(a, b, out, m, k, n) {
		return nil
	}
	// The AMD64 SIMD build uses its fused Float64 kernel for this shape.
	leftTransposed := !(runtime.GOARCH == "amd64" && f32NativeKernels) &&
		m >= 8 && a.Strides()[0] == 1 && a.Strides()[1] >= m
	leftGEMV := leftTransposed && n == 1
	leftNarrow := leftTransposed && m >= 16 && k >= 32 && n >= 2 && n <= 4
	if a.Dtype() == tensor.F64 &&
		((gemmF64AMX != nil && gemmF64AMX(a, b, out, m, k, n)) ||
			(leftGEMV && matmulLeftTransposedGEMVF64(a, b, out, m, k, reuseOutput)) ||
			(leftNarrow && matmulLeftTransposedNarrow(a, b, out, m, k, n)) ||
			(b.Strides()[0] == 1 && matmulRightTransposedF64(a, b, out, m, k, n))) {
		dst := out.Storage().F64()[:m*n]
		if !slices.ContainsFunc(dst, math.IsNaN) {
			return nil
		}
		// The operand order in a machine instruction determines which NaN
		// payload survives. Replay the ordinary kernel for these results.
		clear(dst)
	}
	if a.Dtype() == tensor.F32 && matmulViewsF32(a, b, out, m, k, n) {
		return nil
	}
	if f32NativeKernels && a.Dtype() == tensor.F32 && matmulRightTransposedSIMDF32(a, b, out, m, k, n) {
		return nil
	}
	if f32NativeKernels && a.Dtype() == tensor.F32 && matmulBatchedTransposedSIMDF32(a, b, out, m, k, n) {
		return nil
	}
	if !f32NativeKernels && a.Dtype() == tensor.F32 {
		if (leftGEMV && matmulLeftTransposedGEMVF32(a, b, out, m, k)) ||
			(leftNarrow && matmulLeftTransposedNarrow(a, b, out, m, k, n)) ||
			matmulRightTransposedF32(a, b, out, m, k, n) || matmulWidenedF32(a, b, out, m, k, n) {
			return nil
		}
	}
	ac, bc := matContiguous(a), matContiguous(b)

	switch a.Dtype() {
	case tensor.F64:
		A := ac.Storage().F64()[ac.Offset():][:m*k]
		B := bc.Storage().F64()[bc.Offset():][:k*n]
		C := out.Storage().F64()
		if reuseOutput {
			clear(C[:m*n])
		}
		if m == 1 {
			// Single-row (GEMV, the decode shape): the row-band split above
			// degenerates to ONE chunk — the whole product ran serial on the
			// caller while the §V22 decode profile showed it as the dominant
			// cost. Split over COLUMN ranges of C instead: each worker owns a
			// disjoint j-range, and every C[j] still accumulates its k products
			// in one ascending-p pass, so the result stays bit-identical to the
			// band kernel and ref (§V3, §V11 tol 0).
			parallelWork(n, k, func(loCol, hiCol int) {
				gemvF64Cols(A, B, C, k, n, loCol, hiCol)
			})
			return nil
		}
		if m*k*n < matmulInlineWork {
			// Small matmul (e.g. a training step's tiny layers): compute-cheap but it
			// would pay the pool's fork/join + worker-spin machinery per op. Run it
			// serial on the caller — measurably faster in the many-small-ops regime,
			// while larger matmuls still fan out. Bit-identical: one unsplit band is the
			// same ascending accumulation as the row-band chunks (§V3, §V11 tol 0). Only
			// matmul uses this higher gate — bandwidth-bound elementwise and expensive-
			// per-element transcendentals keep parThreshold so they still parallelize.
			gemmF64Band(A, B, C, 0, m, k, n)
			return nil
		}
		if gemmF64Full(A, B, C, m, k, n) {
			if f32NativeKernels || !slices.ContainsFunc(C[:m*n], math.IsNaN) {
				return nil
			}
			// Replay exceptional products to keep the default build's
			// scalar NaN payload selection.
			clear(C[:m*n])
		}
		parallelWork(m, k*n, func(loRow, hiRow int) {
			gemmF64Band(A, B, C, loRow, hiRow, k, n)
		})
	case tensor.F32:
		A := ac.Storage().F32()[ac.Offset():][:m*k]
		B := bc.Storage().F32()[bc.Offset():][:k*n]
		C := out.Storage().F32()[:m*n]
		gemmF32(A, B, C, m, k, n)
	default:
		return fmt.Errorf("cpu: unsupported dtype %v", a.Dtype())
	}
	return nil
}

// matmulLeftTransposedGEMVF64 computes Aᵀ·b as bᵀ·A. Reuse the
// ordered row kernel on A's physical layout without copying the matrix.
func matmulLeftTransposedGEMVF64(a, b, out *tensor.Tensor, m, k int, reuseOutput bool) bool {
	b = matContiguous(b)
	x := b.Storage().F64()[b.Offset():][:k]
	weights := a.Storage().F64()[a.Offset():]
	stride := a.Strides()[1]
	dst := out.Storage().F64()[:m]
	if reuseOutput {
		clear(dst)
	}
	parallelWork(m, k, func(lo, hi int) {
		gemvF64Cols(x, weights, dst, k, stride, lo, hi)
	})
	return true
}

func matmulLeftTransposedGEMVF32(a, b, out *tensor.Tensor, m, k int) bool {
	b = matContiguous(b)
	x := b.Storage().F32()[b.Offset():][:k]
	weights := a.Storage().F32()[a.Offset():]
	stride := a.Strides()[1]
	dst := out.Storage().F32()[:m]
	parallelWork(m, k, func(lo, hi int) {
		acc := getF64(hi - lo)
		defer putF64(acc)
		gemvColsToF64(x, weights, *acc, k, stride, lo, hi)
		for j, value := range *acc {
			dst[lo+j] = float32(value)
		}
	})
	// Swapped multiplication operands can select different NaN payloads.
	for _, value := range dst {
		if value != value {
			return false
		}
	}
	return true
}

// gemvF64Cols computes C[0, lo:hi] of the single-row product C[1,n] =
// A[1,k]·B[k,n]: for each owned column j the k contributions accumulate in
// ascending-p order — exactly the order gemmF64Band's remainder-row loop uses —
// so a column-split GEMV is bit-identical to the serial band (§V3). The p-outer
// / j-inner loop keeps B access contiguous (an axpy over the owned segment of
// each B row); C starts zeroed by the tensor allocation, matching the band
// kernel's += contract.
func gemvF64Cols(A, B, C []float64, k, n, lo, hi int) {
	gemvColsToF64(A, B, C[lo:hi:hi], k, n, lo, hi)
}

func gemvColsToF64[T float32 | float64](A, B []T, c []float64, k, stride, lo, hi int) {
	// FOUR B ROWS PER PASS OVER C. The one-row form reads and writes every owned c element once
	// per k, so each element carries a load-FMA-store chain through memory k times over; taking
	// four rows at a time keeps the running value in a register across four contributions and
	// cuts the c traffic and the chain by four.
	//
	// BIT-IDENTICAL, and that is the reason for the shape: each element still takes its
	// contributions one at a time in ascending p (v += a0*b0[j], then a1*b1[j], …), NOT as a
	// summed group. Adding the four products together first would reassociate and move the last
	// bits, which the whole matmul parity surface forbids.
	p := 0
	//perfscan:ignore PS3051,PS3066 init() kernel registration, one-time | init() std.add registration, one-time startup
	for ; p+3 < k; p += 4 {
		a0, a1, a2, a3 := float64(A[p]), float64(A[p+1]), float64(A[p+2]), float64(A[p+3])
		b0 := B[p*stride+lo : p*stride+hi : p*stride+hi]
		b1 := B[(p+1)*stride+lo : (p+1)*stride+hi : (p+1)*stride+hi]
		b2 := B[(p+2)*stride+lo : (p+2)*stride+hi : (p+2)*stride+hi]
		b3 := B[(p+3)*stride+lo : (p+3)*stride+hi : (p+3)*stride+hi]
		for j, v0 := range b0 {
			v := c[j]
			v += a0 * float64(v0)
			v += a1 * float64(b1[j])
			v += a2 * float64(b2[j])
			v += a3 * float64(b3[j])
			c[j] = v
		}
	}
	for ; p < k; p++ {
		ap := float64(A[p])
		bp := B[p*stride+lo : p*stride+hi : p*stride+hi]
		for j, bv := range bp {
			c[j] += ap * float64(bv)
		}
	}
}

func init() {
	std.add(backend.OpMatMul, tensor.F16, matmulKernel)
	std.add(backend.OpMatMul, tensor.BF16, matmulKernel)
	std.add(backend.OpMatMul, tensor.F32, matmulKernel)
	std.add(backend.OpMatMul, tensor.F64, matmulKernel)
	std.add(backend.OpTiedProjection, tensor.F32, hostmatmul.TiedProjection)
	std.add(backend.OpTiedProjection, tensor.F64, hostmatmul.TiedProjection)
}
