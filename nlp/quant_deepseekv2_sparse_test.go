package nlp_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestQuantDeepSeekV2SkipsOnlyFiniteInactiveExperts(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	data := quantDeepSeekV2GGUFBytes(t, newQuantTestDeepSeekV2())
	for _, tc := range []struct {
		name     string
		badScale bool
	}{
		{"finite", false},
		{"inactiveNaN", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := gguf.ReadRaw(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			// A tied router selects experts 0 and 1. In the dense oracle a
			// NaN in expert 3 still propagates through its zero mixture weight.
			clear(raw.Tensors["blk.1.ffn_gate_inp.weight"].Data)
			if tc.badScale {
				bank := raw.Tensors["blk.1.ffn_gate_exps.weight"].Data
				binary.LittleEndian.PutUint16(bank[3*(len(bank)/4):], 0x7e00)
			}
			model, err := nlp.QuantDeepSeekV2FromMappedGGUF(&gguf.RawFileHandle{RawFile: raw})
			if err != nil {
				t.Fatal(err)
			}
			defer model.Close()
			ctx := backend.NewContext().WithBackend(cpu)
			want, err := model.Forward(ctx, []int{3})
			if err != nil {
				t.Fatal(err)
			}
			prompt := []int{3, 1, 7, 2, 5, 8}
			dense := ctx.WithOpBackend(backend.OpAdd, backend.CPU)
			batchWant, err := model.Forward(dense, prompt)
			if err != nil {
				t.Fatal(err)
			}
			if !tc.badScale {
				// Instrument the projection geometry of an inactive expert.
				// Its bank bytes remain the finite, validated checkpoint.
				// Any attempt to evaluate it now reports a shape error.
				model.Blocks[1].MoE.Experts[3].Gate.In++
				routed := ctx.WithOpBackend(backend.OpMul, backend.CPU)
				if _, err := model.DecodeStep(routed, model.NewCache(), 3, 0); err == nil {
					t.Fatal("explicit operator route should still evaluate the dense reference")
				}
			}
			batchGot, err := model.Forward(ctx, prompt)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range batchWant.Storage().F32() {
				if tc.badScale && !math.IsNaN(float64(v)) {
					t.Fatalf("expected dense NaN at row element %d", i)
				}
				if math.Float32bits(batchGot.Storage().F32()[i]) != math.Float32bits(v) {
					t.Fatalf("batch output differs at %d", i)
				}
			}
			if backend.Default() == cpu {
				implicit, err := model.Forward(nil, prompt)
				if err != nil {
					t.Fatal(err)
				}
				for i, v := range batchGot.Storage().F32() {
					if math.Float32bits(implicit.Storage().F32()[i]) != math.Float32bits(v) {
						t.Fatalf("default CPU output differs at %d", i)
					}
				}
			}
			if !tc.badScale {
				if _, err := model.Forward(dense, prompt); err == nil {
					t.Fatal("overridden prefill skipped an expert")
				}
				if _, err := model.Forward(ctx.WithRecorder(autograd.NewTapeOn(cpu)), prompt); err == nil {
					t.Fatal("recorded prefill skipped an expert")
				}
			}
			got, err := model.DecodeStep(ctx, model.NewCache(), 3, 0)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range want.Storage().F32() {
				g := got.Storage().F32()[i]
				if tc.badScale && !math.IsNaN(float64(v)) {
					t.Fatalf("expected nonfinite oracle output at %d", i)
				}
				if math.Float32bits(g) != math.Float32bits(v) {
					t.Fatalf("logit %d: got %g, dense %g", i, g, v)
				}
			}
		})
	}
}
