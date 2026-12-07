//go:build !darwin || !arm64 || !cgo || !goexperiment.simd

package cpu

func mhaBwdLongHeads(q, g, dQ, dK, dV, pack []float32, geo mhaGeo, bands int, saved *gptSavedAttention) bool {
	return false
}
