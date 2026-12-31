package simd

import (
	"math"
	"testing"
)

func TestLogExactVectorPrefix(t *testing.T) {
	a, b := make([]float64, 65), make([]float32, 65)
	for i := range a {
		a[i] = math.Ldexp(1.3, i-32)
		b[i] = float32(a[i])
	}
	a[37], b[37] = math.SmallestNonzeroFloat64, 0
	if n := logExactPrefix(a, a); n != 36 {
		t.Fatalf("F64 prefix %d", n)
	}
	if n := logExactPrefix(b, b); n != 36 {
		t.Fatalf("F32 prefix %d", n)
	}
}
