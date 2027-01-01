//go:build !arm64

package nn

const adamBlock = 256

func adamSparseCandidate([]float32, []bool, *adamF32Coefficients) bool                       { return false }
func adamSparseStep([]float32, []float32, []float32, []float32, []bool, adamF32Coefficients) {}
