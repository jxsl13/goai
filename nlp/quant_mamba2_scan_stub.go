//go:build !goexperiment.simd || !arm64

package nlp

func scanMambaChannels(result, state, x, b, c []float64, decay float64) int { return 0 }
