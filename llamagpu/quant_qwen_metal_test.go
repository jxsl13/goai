//go:build darwin && cgo

package llamagpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/llamagpu"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantDecoderQwenAttentionMatchesReference(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal GPU unavailable")
	}
	for _, tc := range []struct {
		name        string
		mixed, norm bool
	}{
		{name: "qwen2"},
		{name: "qwen2_mixed", mixed: true},
		{name: "qwen3", norm: true},
		{name: "qwen3_mixed", mixed: true, norm: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := nlp.LlamaConfig{Vocab: 64, Ctx: 32, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 256, Eps: 1e-5, RopeBase: 10000}
			model, err := nlp.NewLlama(cfg, 23)
			if err != nil {
				t.Fatal(err)
			}
			makeBias := func(width int, scale float64) *tensor.Tensor {
				bias := tensor.New(tensor.F64, tensor.Shape{width})
				for i := range width {
					bias.SetF64(scale*float64(i%13-6), i)
				}
				return bias
			}
			for i, b := range model.Blocks {
				if tc.norm {
					b.QNorm = nn.NewRMSNorm(tensor.F64, 64)
					b.QNorm.Eps = 0.02
					if i == 0 {
						b.KNorm = nn.NewRMSNorm(tensor.F64, 64)
						b.KNorm.Eps = 0.04
					}
				} else {
					b.Bq = makeBias(256, 0.2)
					b.Bv = makeBias(128, 0.15)
					if i == 0 {
						b.Bk = makeBias(128, 0.1)
					}
				}
			}
			quant, err := nlp.QuantizeLlama(model, gguf.Q4_K)
			if err != nil {
				t.Fatal(err)
			}
			defer quant.Close()
			if tc.mixed {
				for i, b := range quant.Blocks {
					source := model.Blocks[i].Wv
					in, out := source.Shape()[0], source.Shape()[1]
					weight := tensor.New(tensor.F64, tensor.Shape{out, in})
					for row := range out {
						for col := range in {
							weight.SetF64(source.AtF64(col, row), row, col)
						}
					}
					raw, err := gguf.Quantize(weight, gguf.Q6_K)
					if err != nil {
						t.Fatal(err)
					}
					b.Wv = &nn.QuantLinear{Weight: raw, QT: gguf.Q6_K, In: in, Out: out}
				}
			}
			d, err := llamagpu.NewQuant(quant)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			ctx := backend.NewContext().WithBackend(backend.Reference())
			prompt := make([]int, 25)
			for i := range prompt {
				prompt[i] = (5 + 7*i) % cfg.Vocab
			}
			check := func(got []float32, want *tensor.Tensor, label string) {
				t.Helper()
				var worst float64
				index := 0
				for i, value := range got {
					expected := want.AtF64(i/cfg.Vocab, i%cfg.Vocab)
					relative := math.Abs(float64(value)-expected) / math.Max(1, math.Abs(expected))
					if math.IsNaN(relative) || relative > worst {
						worst, index = relative, i
					}
				}
				if !(worst <= 1e-2) {
					t.Fatalf("%s logit[%d] normalized error %g, got %g, want %g",
						label, index, worst, got[index], want.AtF64(index/cfg.Vocab, index%cfg.Vocab))
				}
			}
			for _, length := range []int{8, 24} {
				got, err := d.StepN(prompt[:length], 0)
				if err != nil {
					t.Fatal(err)
				}
				want, err := quant.Forward(ctx, prompt[:length])
				if err != nil {
					t.Fatal(err)
				}
				check(got, want, "prefill")
				next, err := d.Step(prompt[length], length)
				if err != nil {
					t.Fatal(err)
				}
				all, err := quant.Forward(ctx, prompt[:length+1])
				if err != nil {
					t.Fatal(err)
				}
				last, err := all.Slice(0, length, length+1)
				if err != nil {
					t.Fatal(err)
				}
				check(next, last, "continuation")
			}
		})
	}
}
