//go:build !arm64 || purego

package realfft

func image32(_ Geometry, _, _ []float32, _ bool) bool { return false }
