//go:build darwin && cgo

package gpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestMappedMetalSinkAttentionPrefillMatchesDecode(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, func(string) gguf.QuantType { return gguf.Q4_K })
	newDecoder := func(useSinks bool) *Decoder {
		t.Helper()
		d, err := NewQuantMetalFromGGUF(raw, cfg.Ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		if d.kvStorage != kvF16 {
			t.Fatal("fixture did not use a binary16 cache")
		}
		if useSinks {
			for i := range d.blocks {
				s, err := d.ops.newBuffer([]float32{8, -8, 2, -1.5})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(s.Release)
				d.blocks[i].attentionSinks = s
			}
			d.blocks[0].attentionWindow = 8
		}
		return d
	}
	prefill, decode, plain := newDecoder(true), newDecoder(true), newDecoder(false)
	const count = 18
	tokens := make([]int, count+1)
	for i := range tokens {
		tokens[i] = (i*13 + 19) % cfg.Vocab
	}
	without, err := plain.StepNLast(tokens[:count], 0)
	if err != nil {
		t.Fatal(err)
	}
	with, err := prefill.StepNLast(tokens[:count], 0)
	if err != nil {
		t.Fatal(err)
	}
	var difference float64
	for j := range with {
		difference = max(difference, math.Abs(float64(with[j]-without[j])))
	}
	if difference < 1e-3 {
		t.Fatal("the learned sinks and sliding window had no effect on the fixture")
	}
	check := func(got, want []float32) {
		t.Helper()
		for j := range got {
			if delta := math.Abs(float64(got[j] - want[j])); !(delta < 0.008*max(1, math.Abs(float64(want[j])))) {
				t.Fatalf("logit %d: prefill %g, serial decode %g", j, got[j], want[j])
			}
		}
	}
	for i, token := range tokens {
		logits, err := decode.Step(token, i)
		if err != nil {
			t.Fatal(err)
		}
		switch i {
		case count - 1:
			check(with, logits)
		case count:
			next, err := prefill.Step(token, i)
			if err != nil {
				t.Fatal(err)
			}
			check(next, logits)
		}
	}
}
