//go:build !arm64

package hostdora

func updatePrefix(_, _ []float32, _ []float64, _ float64) int             { return 0 }
func normalizePrefix(_, _, _ []float32, _ []float64) int                  { return 0 }
func directionPrefix(_, _, _ []float32, _, _, _ []float64, _ float32) int { return 0 }
