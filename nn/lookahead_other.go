//go:build !arm64

package nn

func lookaheadCapturePrefix(fast []float32, slow []float64) int                        { return 0 }
func lookaheadPrefix[T float32 | float64](fast []T, slow []float64, alpha float64) int { return 0 }
