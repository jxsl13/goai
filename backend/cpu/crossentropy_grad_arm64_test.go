package cpu

import (
	"math"
	"testing"
)

func TestCrossEntropyPlainGradientF32NEONBits(t *testing.T) {
	for _, classes := range []int{32, 33, 513} {
		exp, got := make([]float64, classes), make([]float32, classes)
		var total float64
		for i := range exp {
			exp[i] = math.Exp(-float64(i*71%223) / 31)
			total += exp[i]
		}
		exp[1] = 0
		for _, target := range []int{0, classes - 1} {
			for _, divisor := range []float64{1, 2, 8, 127, 256, 257} {
				factor, multiply := crossEntropyBatchFactor(divisor)
				if !tryCrossEntropyPlainGradientF32(got, exp, target, total, divisor, factor, multiply) {
					t.Fatal("expected the native gradient")
				}
				for i, value := range got {
					var q float64
					if i == target {
						q = 1
					}
					want := float32((exp[i]/total - q) / divisor)
					if math.Float32bits(value) != math.Float32bits(want) {
						t.Fatalf("classes %d target %d divisor %g index %d: got %x, want %x", classes, target, divisor, i, value, want)
					}
				}
			}
		}
	}
}
