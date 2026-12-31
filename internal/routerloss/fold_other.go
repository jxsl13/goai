//go:build !arm64

package routerloss

func foldWide(dst, src []float64) bool { return false }
