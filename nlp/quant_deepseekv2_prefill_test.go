package nlp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestDeepSeekGroupedPrefillMatchesDense(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	const dim, experts = 256, 3
	for _, tc := range []struct {
		hidden int
		down   gguf.QuantType
	}{{32, gguf.Q8_0}, {256, gguf.Q8_0}, {256, gguf.Q4_K}} {
		hidden := tc.hidden
		t.Run(fmt.Sprintf("hidden%d-down%d", hidden, tc.down), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(123, 456))
			projection := func(in, out int, qt gguf.QuantType) *nn.QuantLinear {
				a := tensor.New(tensor.F32, tensor.Shape{out, in})
				for i := range a.Storage().F32() {
					a.Storage().F32()[i] = rng.Float32() - .5
				}
				packed, err := gguf.Quantize(a, qt)
				if err != nil {
					t.Fatal(err)
				}
				return &nn.QuantLinear{In: in, Out: out, QT: qt, Weight: packed}
			}
			swiglu := func() *nn.QuantSwiGLU {
				return &nn.QuantSwiGLU{Gate: projection(dim, hidden, gguf.Q4_K), Up: projection(dim, hidden, gguf.Q4_K), Down: projection(hidden, dim, tc.down)}
			}
			moe := &QuantDeepSeekMoE{Router: tensor.New(tensor.F32, tensor.Shape{dim, experts}), Shared: swiglu(), TopK: 1, Scale: 1.75}
			defer moe.Close()
			for e := range experts {
				moe.Router.Storage().F32()[e*experts+e] = 1
				moe.Experts = append(moe.Experts, swiglu())
			}
			model := QuantDeepSeekV2{boundedExperts: map[*QuantDeepSeekMoE]func() bool{moe: func() bool { return true }}}
			for _, rows := range []int{2, 7, 15, 16, 17, 63, 64, 65} {
				x := tensor.New(tensor.F32, tensor.Shape{rows, dim})
				values := x.Storage().F32()
				for i := range values {
					values[i] = rng.Float32() - .5
				}
				// Expert zero gets a singleton while the other groups cross the native tile thresholds.
				for i := range rows {
					id := 0
					if i > 0 {
						id = 1 + i%2
					}
					values[i*dim+id] = 2
				}
				if tc.down == gguf.Q4_K && rows >= 16 {
					// This row is outside expert zero's route. Its gate/up
					// product can nevertheless affect native half-operand fallback.
					for k := experts; k < dim; k++ {
						values[dim+k] *= 4096
					}
				}
				want, err := moe.Forward(ctx, x)
				if err != nil {
					t.Fatal(err)
				}
				got, err := model.prefillExperts(ctx, moe, x)
				if err != nil {
					t.Fatal(err)
				}
				for i, v := range want.Storage().F32() {
					if math.Float32bits(v) != math.Float32bits(got.Storage().F32()[i]) {
						t.Fatalf("%d rows: output %d differs", rows, i)
					}
				}
			}
		})
	}
}

// BenchmarkDeepSeekCPUForward times all prompt logits on the same trained
// CPU model. Explicit CPU routing retains the dense expert reference.
func BenchmarkDeepSeekCPUForward(b *testing.B) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_DEEPSEEK_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	m, err := QuantDeepSeekV2FromMappedGGUF(raw)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	tok, err := BPEFromGGUF(raw.Metadata)
	if err != nil {
		b.Fatal(err)
	}
	ids := tok.Encode("The public library is comparing the cost of new books, training sessions, and additional staff for local branches.")
	for _, tc := range []struct {
		name string
		ctx  *backend.Context
	}{{"dense", ctx.WithOpBackend(backend.OpAdd, backend.CPU)}, {"routed", ctx}} {
		b.Run(tc.name, func(b *testing.B) {
			if _, err := m.Forward(tc.ctx, ids); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.Forward(tc.ctx, ids); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
