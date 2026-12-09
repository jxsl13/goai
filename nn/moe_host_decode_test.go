package nn_test

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMoEHostDecodeMatchesOperatorRoute(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	ops := ctx.WithOpBackend(backend.OpMul, backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, k := range []int{0, 1, 3, 7, 17} {
			const dim = 256
			model := nn.NewSparseMoE(dt, dim, 32, 7, k, 43, nn.WithLossFreeBalance(.02))
			// A slice of a transpose has a nonzero offset and a nonunit feature stride.
			backing := tensor.New(dt, tensor.Shape{dim, 3})
			for j := range dim {
				backing.SetF64(math.Sin(float64(j)*.67), j, 1)
			}
			transposed, err := backing.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			x, err := transposed.Slice(0, 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			got, logits, err := model.ForwardDecode(ctx, x)
			if err != nil {
				t.Fatal(err)
			}
			want, l, err := model.ForwardDecode(ops, x)
			if err != nil {
				t.Fatal(err)
			}
			for j := range l.Shape()[1] {
				if math.Float64bits(logits.AtF64(0, j)) != math.Float64bits(l.AtF64(0, j)) {
					t.Fatalf("k=%d: logits differ", k)
				}
			}
			if k == 0 {
				if got != nil || want != nil {
					t.Fatal("empty selection returned an expert output")
				}
				continue
			}
			for j := range dim {
				if math.Float64bits(got.AtF64(0, j)) != math.Float64bits(want.AtF64(0, j)) {
					t.Fatalf("%v k=%d column %d: got %g want %g", dt, k, j, got.AtF64(0, j), want.AtF64(0, j))
				}
			}
			counts := model.UpdateLoadBias()
			if !slices.Equal(counts, make([]int, 7)) {
				t.Fatalf("decode altered expert load: %v", counts)
			}
		}
	}
}

func TestMoEHostDecodeBroadcastWidths(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	model := nn.NewSparseMoE(tensor.F64, 8, 12, 2, 2, 11)
	x := tensor.FromFloat64(tensor.Shape{1, 8}, []float64{1, 2, -1, .3, 1, .4, -.7, .3})
	for _, widths := range [][2]int{{3, 3}, {1, 3}, {3, 1}, {0, 0}} {
		for i, width := range widths {
			model.Experts[i].Wdown = tensor.New(tensor.F64, tensor.Shape{12, width})
			if width > 0 {
				nn.XavierUniform(model.Experts[i].Wdown, 12, width, uint64(21+i))
			}
		}
		got, _, err := model.ForwardDecode(ctx, x)
		want, _, oldErr := model.ForwardDecode(ctx.WithOpBackend(backend.OpMul, backend.CPU), x)
		if (err != nil) != (oldErr != nil) {
			t.Fatalf("widths %v: got error %v, control %v", widths, err, oldErr)
		}
		if err != nil {
			continue
		}
		if !got.Shape().Equal(want.Shape()) || !slices.Equal(got.Storage().F64(), want.Storage().F64()) {
			t.Fatalf("widths %v: output differs", widths)
		}
	}
}

func BenchmarkSparseMoESingleTokenCPU(b *testing.B) {
	const dim, hidden, experts = 512, 256, 64
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	model := nn.NewSparseMoE(tensor.F32, dim, hidden, experts, 4, 17)
	rng := rand.New(rand.NewPCG(19, 41))
	var x [32]*tensor.Tensor
	for j := range x {
		x[j] = tensor.New(tensor.F32, tensor.Shape{1, dim})
		for i := range x[j].Storage().F32() {
			x[j].Storage().F32()[i] = float32(rng.NormFloat64() * .3)
		}
	}
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		if _, _, err := model.ForwardDecode(ctx, x[i]); err != nil {
			b.Fatal(err)
		}
		i = (i + 1) % len(x)
	}
}
