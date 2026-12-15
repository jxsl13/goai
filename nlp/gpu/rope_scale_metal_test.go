//go:build darwin && cgo

package gpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestQuantDecoderLinearRopeScaleMatchesReference checks that the Metal
// decoder applies LlamaConfig.RopeScale like the reference backend, and
// that the scale changes the logits.
func TestQuantDecoderLinearRopeScaleMatchesReference(t *testing.T) {
	if !metal.Available() {
		t.Skip("metal: no gpu")
	}
	logits := func(scale float64) [][]float32 {
		cfg := nlp.LlamaConfig{Vocab: 48, Ctx: 40, Dim: 64, Heads: 8, KVHeads: 2, Layers: 3,
			Hidden: 192, Eps: 1e-5, RopeBase: 10000, RopeScale: scale}
		fm, err := nlp.NewLlama(cfg, 11)
		if err != nil {
			t.Fatal(err)
		}
		qm, err := nlp.QuantizeLlama(fm, gguf.Q8_0)
		if err != nil {
			t.Fatal(err)
		}
		defer qm.Close()
		dec, err := gpu.NewQuant(qm)
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Release()
		refCtx := backend.NewContext().WithBackend(backend.Reference())
		cache := qm.NewCache()
		var out [][]float32
		tok := 7
		for pos := range 6 {
			got, err := dec.Step(tok, pos)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := qm.DecodeStep(refCtx, cache, tok, pos)
			if err != nil {
				t.Fatal(err)
			}
			for j := range got {
				want := ref.AtF64(0, j)
				if math.Abs(float64(got[j])-want) > 2e-3*math.Max(1, math.Abs(want)) {
					t.Fatalf("scale %g pos %d logit[%d]: Metal %v, reference %v", scale, pos, j, got[j], want)
				}
			}
			out = append(out, append([]float32(nil), got...))
			tok = (tok*7 + 3) % cfg.Vocab
		}
		return out
	}
	plain, scaled := logits(0), logits(2.5)
	var diff float64
	for pos := range plain {
		for j := range plain[pos] {
			diff = math.Max(diff, math.Abs(float64(plain[pos][j]-scaled[pos][j])))
		}
	}
	if diff < 1e-3 {
		t.Fatalf("RopeScale 2.5 changed the logits by only %g", diff)
	}
}
