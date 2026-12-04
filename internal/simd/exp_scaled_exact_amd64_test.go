//go:build amd64 && goexperiment.simd

package simd

import (
	"simd/archsimd"
	"testing"
)

func TestExpScaledF64ExactDispatch(t *testing.T) {
	src := []float64{0, -1, -2, -3}
	got := TryExpScaledF64Exact(make([]float64, len(src)), src, 1)
	if want := archsimd.X86.AVX2() && archsimd.X86.FMA(); got != want {
		t.Fatalf("vector path %v, want %v", got, want)
	}
}
