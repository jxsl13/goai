//go:build darwin && cgo

package llamagpu_test

import (
	"errors"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/llamagpu"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// The profiling value retains its original Metal type identity.
var _ func(*llamagpu.Decoder, int, int, int) ([]float32, metal.RecorderProfile, error) = (*llamagpu.Decoder).ProfileMetalStep

func TestLegacyNewStillSelectsMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	original := backend.Preference()
	t.Cleanup(func() { backend.SetPreference(original...) })
	backend.SetPreference(backend.CPU)
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 7)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := gpu.New(m); !errors.Is(err, gpu.ErrNoBackend) {
		t.Fatalf("canonical constructor with CPU-only preference: got %v", err)
	}
	d, err := llamagpu.New(m)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	var canonical *gpu.Decoder = d
	logits, err := canonical.Step(1, 0)
	if err != nil || len(logits) != m.Config.Vocab {
		t.Fatalf("legacy decoder returned %d logits, error %v", len(logits), err)
	}
}
