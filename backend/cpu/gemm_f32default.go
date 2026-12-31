//go:build !(amd64 && goexperiment.simd) && !(arm64 && goexperiment.simd)

package cpu

import "github.com/jxsl13/goai/internal/simd"

// gemmF32 computes C[m,n] = A·B, f32 — the portable default. Accumulates in an
// f64 scratch (§V10) then narrows once, so the result is BIT-IDENTICAL to the
// f64 reference (§V3, §V11 tol 0). The perf builds override this entry point
// with f32-NATIVE kernels: gemm_simd.go on amd64+GOEXPERIMENT=simd (ADR-0021)
// and gemm_neon_arm64.go on arm64+GOEXPERIMENT=simd (ADR-0026) — both within
// the ADR-0021 tolerance of ref, not bit-exact.
func gemmF32(A, B, C []float32, m, k, n int) {
	//perfscan:ignore PS3042 non-simd fallback build (not benched path); producer+narrow same band already cache-local
	accP := getF64(m * n) // pooled zeroed f64 accumulation scratch (§V10, §T463)
	acc := *accP
	// A single supervised token (or a decode step) has no row
	// parallelism. Split independent output columns without changing
	// the ascending feature order of any FP64 accumulator.
	if m == 1 && n >= 512 && k >= 64 && k*n >= 1<<18 {
		parallelWork(n, k, func(lo, hi int) {
			gemvColsToF64(A, B, acc[lo:hi], k, n, lo, hi)
			for j := lo; j < hi; j++ {
				C[j] = float32(acc[j])
			}
		})
		// Different instruction operand orders can select different NaN
		// payloads. Replay the original row loop for exceptional products.
		if simd.AllFiniteF32(C[:n]) {
			putF64(accP)
			return
		}
		clear(acc)
	}
	// The narrowing runs INSIDE the band, not after it. Each band already owns rows
	// [loRow,hiRow) of the accumulator, and it owns the same rows of C, so converting them there
	// is disjoint and element-wise — bit-identical, and it removes a serial O(m*n) pass that every
	// f32 matmul used to pay after its parallel section. On the batched ViT forward that tail was
	// 6.4% of the whole forward at one worker, and at twelve it is a pure Amdahl term.
	parallelWork(m, k*n, func(loRow, hiRow int) {
		gemmF32Band(A, B, acc, loRow, hiRow, k, n)
		for i := loRow * n; i < hiRow*n; i++ {
			C[i] = float32(acc[i])
		}
	})
	putF64(accP)
}
