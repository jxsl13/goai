//go:build darwin

package gpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mlxbank"
)

func TestMLX4SharedBudget(t *testing.T) {
	const size = 4 * 256 * 256 / 64 * 36
	bank := func(data []byte) gguf.QuantTensor {
		return gguf.QuantTensor{Shape: []int{4, 256, 256}, GGType: uint32(gguf.MLX4), Data: data}
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: map[string]gguf.QuantTensor{
		"blk.0.ffn_gate_exps.weight": bank(mlxbank.Allocate(size)),
		"blk.0.ffn_up_exps.weight":   bank(make([]byte, size+1)[1:]),
		"blk.1.ffn_gate_exps.weight": bank(mlxbank.Allocate(size)),
	}}}
	m := ModelMemory{routed: routedExperts(raw, 1, 2)}
	for _, tc := range []struct{ host, metal, want int64 }{{100, 2 * size, 100 + size}, {100, size, size}, {math.MaxInt64, 200, 200}} {
		if got := m.UnifiedBudget(tc.host, tc.metal); got != tc.want {
			t.Errorf("UnifiedBudget(%d, %d) = %d, want %d", tc.host, tc.metal, got, tc.want)
		}
	}
	if n, _ := m.ExpertSlotBytes(); n != 0 {
		t.Fatal("MLX cannot stream GGUF slots")
	}
	if _, err := m.StreamExperts(2); err == nil {
		t.Fatal("accepted streaming MLX banks")
	}
}
