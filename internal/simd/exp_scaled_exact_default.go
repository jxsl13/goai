//go:build (!amd64 && !arm64) || !goexperiment.simd

package simd

// TryExpScaledF64Exact leaves the scalar operation to its caller.
func TryExpScaledF64Exact(dst, src []float64, scale float64) bool { return false }
