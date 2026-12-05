//go:build goexperiment.simd && arm64

package cpu

// The row statistics remain f64-accumulated. Only the bandwidth-bound output
// pass narrows once per row and runs four F32 lanes per NEON instruction.
const normF32ForwardFast = true

//go:noescape
func rmsNormNormalizeF32BlocksNeon(out, x, gamma *float32, blocks int, inv float32)

//go:noescape
func layerNormNormalizeF32BlocksNeon(out, x, gamma, beta *float32, blocks int, mean, inv float32)

func rmsNormNormalizeF32(x, gamma, out []float32, inv float32) {
	n := len(gamma)
	nv := n &^ 15
	if nv != 0 {
		rmsNormNormalizeF32BlocksNeon(&out[0], &x[0], &gamma[0], nv>>4, inv)
	}
	for i := nv; i < n; i++ {
		out[i] = x[i] * inv * gamma[i]
	}
}

func layerNormNormalizeF32(x, gamma, beta, out []float32, mean, inv float32) {
	n := len(gamma)
	nv := n &^ 15
	if nv != 0 {
		layerNormNormalizeF32BlocksNeon(&out[0], &x[0], &gamma[0], &beta[0], nv>>4, mean, inv)
	}
	for i := nv; i < n; i++ {
		out[i] = (x[i]-mean)*inv*gamma[i] + beta[i]
	}
}

//go:noescape
func layerNormGradColumns16Neon(dgamma, dbeta, x, up *float32, mean, inv *float64, rows, width int)

// layerNormGradColumnsF32 keeps sixteen parameter gradients in registers across the rows.
func layerNormGradColumnsF32(x, up, dgamma, dbeta []float32, mean, inv []float64, width, lo, hi int) bool {
	const columns = 16
	if len(mean) == 0 || (hi-lo)%columns != 0 {
		return false
	}
	for j := lo; j < hi; j += columns {
		layerNormGradColumns16Neon(&dgamma[j], &dbeta[j], &x[j], &up[j], &mean[0], &inv[0], len(mean), width)
	}
	return true
}
