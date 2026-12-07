//go:build !goexperiment.simd

package cpu

import (
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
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
