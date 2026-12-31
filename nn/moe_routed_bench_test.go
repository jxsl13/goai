package nn_test

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkRoutedMoE includes the router, active SwiGLU experts, output
// combination and gradients of the input and all participating parameters.
func BenchmarkRoutedMoE(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, tc := range []struct{ tokens, dim, hidden, experts, k int }{
		{256, 128, 256, 8, 2},
		{512, 128, 256, 64, 2},
		{1024, 64, 128, 128, 2},
		{128, 64, 128, 8, 8},
		{256, 64, 128, 8, 6},
		{128, 128, 256, 16, 16},
		{128, 128, 256, 32, 2},
		{144, 384, 768, 4, 2},
	} {
		name := fmt.Sprintf("t%d-d%d-e%d-k%d", tc.tokens, tc.dim, tc.experts, tc.k)
		b.Run(name, func(b *testing.B) {
			m := nn.NewSparseMoE(tensor.F32, tc.dim, tc.hidden, tc.experts, tc.k, 1)
			x := tensor.New(tensor.F32, tensor.Shape{tc.tokens, tc.dim})
			rng := rand.New(rand.NewPCG(1, 2))
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(rng.NormFloat64() * 0.1)
			}
			if dir := os.Getenv("GOAI_BENCH_MOE_EXPORT"); dir != "" {
				tensors := map[string]*tensor.Tensor{"x": x, "w": m.Router.W, "b": m.Router.B}
				for i, e := range m.Experts {
					tensors[fmt.Sprintf("gate%d", i)] = e.Wgate
					tensors[fmt.Sprintf("up%d", i)] = e.Wup
					tensors[fmt.Sprintf("down%d", i)] = e.Wdown
				}
				logits, err := m.Router.Forward(backend.NewContext().WithBackend(cpu), x)
				if err != nil {
					b.Fatal(err)
				}
				row := make([]float64, tc.experts)
				routes := tensor.New(tensor.F32, tensor.Shape{tc.tokens, tc.k})
				for t := range tc.tokens {
					for e := range row {
						row[e] = logits.AtF64(t, e)
					}
					ids, _ := nn.TopKGating(row, tc.k)
					for j, e := range ids {
						routes.SetF64(float64(e), t, j)
					}
				}
				tensors["routes"] = routes
				if err := safetensors.SaveFile(filepath.Join(dir, name+".safetensors"), tensors, nil); err != nil {
					b.Fatal(err)
				}
			}
			params := append(m.Params(), x)
			run := func() {
				tape := autograd.NewTapeOn(cpu)
				y, _, err := m.Forward(tape.Context(), x)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnce(y, params); err != nil {
					b.Fatal(err)
				}
				if tape.Grad(x) == nil || tape.Grad(m.Router.W) == nil {
					b.Fatal("missing gradients")
				}
			}
			run()
			b.ReportAllocs()
			for b.Loop() {
				run()
			}
		})
	}
}
