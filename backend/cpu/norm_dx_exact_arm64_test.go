package cpu

import (
	"math"
	"strconv"
	"testing"
)

func TestLayerNormExactNEONRowBits(t *testing.T) {
	const mean, inv = -0.371, 0.427
	for _, width := range []int{33, 64, 69, 512} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			x, up, gamma, dx := make([]float32, width), make([]float32, width), make([]float32, width), make([]float32, width)
			var a, ax [2]float64
			for i := range x {
				x[i] = float32(i*29%113-56) / 17
				up[i] = float32(i*19%137-68) / 23
				gamma[i] = float32(i*41%103-51) / 31
				if i == 17 {
					x[i], up[i] = -math.SmallestNonzeroFloat32, math.Float32frombits(0x80000000)
				}
				v := float64(up[i]) * float64(gamma[i])
				xhat := (float64(x[i]) - mean) * inv
				a[i%2] += v
				ax[i%2] += v * xhat
			}

			sumA, sumAX := lnGradSumsF32(up, gamma, x, mean, inv)
			if sumA != a[0]+a[1] || sumAX != ax[0]+ax[1] {
				t.Fatalf("row reductions = (%x, %x), want (%x, %x)", sumA, sumAX, a[0]+a[1], ax[0]+ax[1])
			}
			meanA, meanAX := sumA/float64(width), sumAX/float64(width)
			done := layerNormDxF32ExactPrefix(up, gamma, x, dx, mean, inv, meanA, meanAX)
			expectedPrefix := 0
			if width >= layerNormExactMinWidth {
				expectedPrefix = width &^ 3
			}
			if done != expectedPrefix {
				t.Fatalf("processed %d values, want %d", done, expectedPrefix)
			}
			for i := range done {
				xhat := (float64(x[i]) - mean) * inv
				v := float64(up[i]) * float64(gamma[i])
				want := float32(inv * (v - meanA - xhat*meanAX))
				if math.Float32bits(dx[i]) != math.Float32bits(want) {
					t.Fatalf("dx[%d] = %08x, want %08x", i, math.Float32bits(dx[i]), math.Float32bits(want))
				}
			}
		})
	}
}
