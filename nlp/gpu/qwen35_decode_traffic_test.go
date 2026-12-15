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
