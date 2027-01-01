//go:build !arm64

package nn

func adEMAMixPrefix[T float32 | float64](p, g []T, m1, m2, v []float64, a *AdEMAMix, ibc1, ibc2 float64, native bool) int {
	return 0
}
