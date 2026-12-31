//go:build !(amd64 && goexperiment.simd) && !(arm64 && goexperiment.simd)

package cpu

import (
	"math"
	"testing"
)

func TestF32SingleRowOrderedColumns(t *testing.T) {
	for _, shape := range [][2]int{{64, 4095}, {64, 4096}, {131, 8193}, {2048, 512}} {
		k, n := shape[0], shape[1]
		a, b := make([]float32, k), make([]float32, k*n)
		for i := range a {
			a[i] = float32(i%53-26) / 17
		}
		for i := range b {
			b[i] = float32(i%89-44) / 39
		}
		for _, bad := range []bool{false, true} {
			if bad {
				a[0] = math.Float32frombits(0x7fc00123)
				b[n-1] = math.Float32frombits(0x7fc00456)
			}
			want := make([]float64, n)
			gemmF32Band(a, b, want, 0, 1, k, n)
			got := make([]float32, n)
			for i := range got {
				got[i] = 77
			}
			gemmF32(a, b, got, 1, k, n)
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
					t.Fatalf("%v at %d got %08x want %08x", shape, i, math.Float32bits(v), math.Float32bits(float32(want[i])))
				}
			}
		}
	}
}
