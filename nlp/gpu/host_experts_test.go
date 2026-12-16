package gpu

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// TestProfileHostExperts removes exactly the host layers' expert banks from
// the Metal weights and from the routed decode traffic.
func TestProfileHostExperts(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	all, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	layers := testutil.Qwen35Fixture.Layers
	if len(all.routedWeights) != layers {
		t.Fatalf("profile has %d routed layers, want %d", len(all.routedWeights), layers)
	}
	for _, host := range []int{0, 1, 3, layers, 99} {
		m, err := ProfileGGUF(raw, WithMetalHostExperts(host))
		if err != nil {
			t.Fatal(err)
		}
		var experts, data int64
		for name, tensor := range raw.Tensors {
			key, ok := strings.CutPrefix(name, "blk.")
			index, rest, _ := strings.Cut(key, ".")
			layer, err := strconv.Atoi(index)
			if ok && err == nil && layer < min(host, layers) && strings.HasSuffix(rest, "_exps.weight") {
				experts += projectionBackingBytes(raw, name, tensor)
				data += int64(len(tensor.Data))
			}
		}
		if m.HostExperts != data {
			t.Fatalf("%d host layers report %d host expert bytes, want %d", host, m.HostExperts, data)
		}
		fixed, err := m.fixedMetalBytes(1)
		if err != nil {
			t.Fatal(err)
		}
		allFixed, err := all.fixedMetalBytes(1)
		if err != nil {
			t.Fatal(err)
		}
		if host > 0 && fixed >= allFixed {
			t.Fatalf("%d host layers still need %d fixed Metal bytes, all-Metal needs %d", host, fixed, allFixed)
		}
		if host > 0 && experts == 0 {
			t.Fatal("the fixture has no expert banks")
		}
		if m.MetalWeights != all.MetalWeights-experts || m.Weights != all.Weights {
			t.Fatalf("%d host layers: Metal %d, host %d; want Metal %d, host %d",
				host, m.MetalWeights, m.Weights, all.MetalWeights-experts, all.Weights)
		}
		if got := len(m.routedWeights); got != layers-min(host, layers) {
			t.Fatalf("%d host layers leave %d routed Metal layers", host, got)
		}
		for _, bank := range m.routedWeights {
			if bank.layer < host {
				t.Fatalf("host layer %d still counts as Metal traffic", bank.layer)
			}
		}
	}
	dense, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer dense.Close()
	if _, err := ProfileGGUF(dense, WithMetalHostExperts(1)); err == nil {
		t.Fatal("a model without routed experts accepted host experts")
	}
}
