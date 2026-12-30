//go:build !goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestFloat32AMXMatchesPortable(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	t.Run("one tile", func(t *testing.T) {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, 16, 35, 32)
	})
	t.Run("multiple tiles", func(t *testing.T) {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, 64, 261, 160)
	})
}

func TestFloat32AMXOddTileDrain(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, k, n = 48, 35, 64
	a := widenedFixture(t, m, k, false, 13)
	b := widenedFixture(t, k, n, true, 31)
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	acc := make([]float64, m*n)
	gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), acc, 0, m, k, n)
	if !matmulWidenedF32AMX(a, b, out, m, k, n) {
		t.Fatal("finite product rejected")
	}
	for i, x := range out.Storage().F32() {
		if math.Float32bits(x) != math.Float32bits(float32(acc[i])) {
			t.Fatalf("element %d got %g want %g", i, x, float32(acc[i]))
		}
	}
	// Exercise the exceptional scan at the last element of the last tile.
	a = tensor.Full(tensor.F32, tensor.Shape{m, k}, 1)
	b = tensor.Full(tensor.F32, tensor.Shape{k, n}, 1)
	a.SetF64(math.MaxFloat32, m-1, k-1)
	b.SetF64(2, k-1, n-1)
	if !matmulWidenedF32AMX(a, b, out, m, k, n) || !math.IsInf(out.AtF64(m-1, n-1), 1) {
		t.Fatal("positive overflow must survive narrowing")
	}
	b.SetF64(math.NaN(), k-1, n-1)
	if matmulWidenedF32AMX(a, b, out, m, k, n) {
		t.Fatal("expected NaN replay")
	}
}
