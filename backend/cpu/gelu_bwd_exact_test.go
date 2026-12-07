package cpu

import (
	"math"
	"strconv"
	"testing"
)

func TestGELUGradF32ExactCentralBlocks(t *testing.T) {
	for _, size := range []int{127, 128, 259, 4097} {
		t.Run(strconv.Itoa(size), func(t *testing.T) {
			x, grad, dst := make([]float32, size), make([]float32, size), make([]float32, size)
			for i := range x {
				x[i] = float32((i*71)%257-128) / 137
				grad[i] = float32((i*17)%123-61) / 31
			}
			copy(x[1:], []float32{
				math.Float32frombits(0x80000000), math.SmallestNonzeroFloat32,
				math.MaxFloat32, -math.MaxFloat32, float32(math.Inf(1)),
				float32(math.Inf(-1)), math.Float32frombits(0x7fc00042), -100, 100,
			})
			grad[size-1] = float32(math.Inf(1))
			geluGradF32Exact(dst, x, grad)
			for i, value := range dst {
				want := float32(geluGradF64(float64(x[i]), float64(grad[i])))
				if math.Float32bits(value) != math.Float32bits(want) && !(value != value && want != want) {
					t.Fatalf("gradient at %d = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(want))
				}
			}
		})
	}
}
