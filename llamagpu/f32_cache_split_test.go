//go:build darwin && cgo

package llamagpu

import (
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

func TestPrefillSplitsIntoFloatCaches(t *testing.T) {
	if !metal.Available() || !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal encoder timestamps")
	}
	cfg := nlp.LlamaConfig{Dim: 64, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 128, Vocab: 48, Ctx: 64, Eps: 1e-5, RopeBase: 10000}
	m, err := nlp.NewLlama(cfg, 13)
	if err != nil {
		t.Fatal(err)
	}
	d, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	for _, pos := range []int{0, 17} {
		tokens := []int{1, 4, 8, 2, 7, 3, 6, 9, 10, 5, 12, 16, 3, 1, 7, 2, 11}
		want, err := d.StepNLast(tokens, pos)
		if err != nil {
			t.Fatal(err)
		}
		profile := profilePrefill(t, d, tokens, pos, want)
		splits := 0
		for _, event := range profile.Events {
			switch event.Label {
			case "rope_pair_split":
				splits++
			case "copy2d":
				t.Fatalf("position %d copied a QKV band after projection", pos)
			}
		}
		if splits != cfg.Layers {
			t.Fatalf("position %d recorded %d rotary splits, want %d", pos, splits, cfg.Layers)
		}
	}
}
