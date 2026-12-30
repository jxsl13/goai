//go:build !purego

package classic

import (
	"math/rand/v2"
	"testing"
)

func TestPCAWideGramOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 11))
	for d := 4; d <= 131; d++ {
		a, b := make([]float64, 4*d), make([]float64, 4*d)
		for i := range a {
			a[i] = rng.NormFloat64()
			b[i] = rng.NormFloat64()
		}
		const stride = 11
		dst := make([]float64, 4*stride)
		pcaGramTile(dst, a, b, d, stride)
		for i := range 4 {
			for j := range stride {
				var want float64
				if j < 4 {
					for k := range d {
						want += a[i*d+k] * b[j*d+k]
					}
				}
				if got := dst[i*stride+j]; got != want {
					t.Fatalf("width=%d (%d,%d) got %g want %g", d, i, j, got, want)
				}
			}
		}
	}
}
