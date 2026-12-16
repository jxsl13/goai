package gpu

import (
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQwen35MoEProfileKeepsResidentExperts(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !m.Batchable || !m.RoutedDecode() || m.decodeWeightBytes(1) >= m.MetalWeights {
		t.Fatalf("single-stream estimate must omit unselected experts: %+v", m)
	}
	if m.decodeWeightBytes(2) != m.MetalWeights {
		t.Fatalf("the fixture routes 8 of 16 experts, so two streams can touch %d bytes, got %d",
			m.MetalWeights, m.decodeWeightBytes(2))
	}
	request := MetalMemoryRequest{
		Budget: m.decodeWeightBytes(1), Slots: 1, Context: 128, ScratchRows: 32, Paged: true,
	}
	if _, err := m.PlanMetalMemory(request); err == nil {
		t.Fatal("the allocator accepted a budget that covers only the active experts")
	}
}

func TestCPUExpertMemoryBudget(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	base, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	var bytes int64
	for _, suffix := range []string{"gate_exps", "up_exps", "down_exps", "gate_inp"} {
		bytes += int64(len(raw.Tensors["blk.0.ffn_"+suffix+".weight"].Data))
	}
	for _, tc := range []struct {
		layers []int
		count  int
	}{
		{nil, 0}, {[]int{0}, 1}, {[]int{1, 3}, 2}, {[]int{0, 1, 2, 3}, 4}, {[]int{2, 2}, 1},
	} {
		layers, n := tc.layers, tc.count
		m, err := ProfileGGUF(raw, WithMetalCPUExperts(layers))
		if err != nil {
			t.Fatal(err)
		}
		moved := int64(n) * bytes
		if m.Weights != base.Weights || m.HostExpertBytes != moved || base.MetalWeights-m.MetalWeights < moved {
			t.Fatalf("layers=%d, total=%d host=%d Metal=%d", n, m.Weights, m.HostExpertBytes, m.MetalWeights)
		}
		if m.decodeWeightBytes(1) <= 0 || m.decodeWeightBytes(2) != m.MetalWeights+m.HostExpertBytes {
			t.Fatalf("host traffic missing at %d layers: %d / %d", n, m.decodeWeightBytes(1), m.decodeWeightBytes(2))
		}
		if m.UnifiedBudget(base.Weights, base.Weights) != base.Weights || m.UnifiedBudget(base.Weights, base.Weights-moved) != base.Weights {
			t.Fatalf("incorrect host or device limit for %d layers", n)
		}
	}
	for _, i := range []int{-1, testutil.Qwen35Fixture.Layers} {
		if _, err := ProfileGGUF(raw, WithMetalCPUExperts([]int{i})); err == nil {
			t.Fatalf("accepted invalid layer index %d", i)
		}
	}
}
