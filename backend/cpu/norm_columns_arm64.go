package cpu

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
