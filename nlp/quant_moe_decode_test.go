package nlp_test

import (
	"math"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantMoEHostRow(t *testing.T) {
	previous := backend.Preference()
	backend.SetPreference(backend.CPU, backend.Ref)
	t.Cleanup(func() { backend.SetPreference(previous...) })
	ctx := backend.NewContext()
	if ctx.Backend.Name() != backend.CPU {
		t.Fatal("expected the registered CPU backend")
	}
	ops := ctx.WithOpBackend(backend.OpMul, backend.CPU)
	const dim = 256
	m, err := nlp.NewMixtral(nlp.MixtralConfig{
		Vocab: 64, Ctx: 16, Dim: dim, Heads: 4, KVHeads: 2, Layers: 1,
		Hidden: 32, Experts: 4, TopK: 2, Eps: 1e-5, RopeBase: 10000,
	}, 19)
	if err != nil {
		t.Fatal(err)
	}
	q, err := nlp.QuantizeMixtral(m, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { q.Close() })
	moe := q.Blocks[0].MoE
	// A slice of a transpose has a nonzero offset and nonunit feature stride.
	src := tensor.New(tensor.F32, tensor.Shape{dim, 2})
	for i := range dim {
		src.SetF64(math.Sin(float64(i)+0.4), i, 1)
	}
	view, err := src.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	x, err := view.Slice(0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	match := func() {
		t.Helper()
		got, err := moe.Forward(ctx, x)
		if err != nil {
			t.Fatal(err)
		}
		want, err := moe.Forward(ops, x)
		if err != nil {
			t.Fatal(err)
		}
		bitsEqualTensor(t, "top "+strconv.Itoa(moe.TopK), got, want)
	}
	for _, k := range []int{0, 1, 2, 4, 8} {
		moe.TopK = k
		match()
	}

	// The scalar expert can broadcast across the other experts' outputs.
	// Use a fresh linear handle for the smaller matrix.
	down := moe.Experts[0].Down
	t.Cleanup(func() { down.Close() })
	moe.Experts[0].Down = &nn.QuantLinear{
		Weight: down.Weight[:len(down.Weight)/down.Out], QT: down.QT, In: down.In, Out: 1,
	}
	match()

	// A declared width does not entitle an invalid weight to an output allocation.
	moe.Experts = moe.Experts[:1]
	moe.TopK = 1
	moe.Router = tensor.New(tensor.F32, tensor.Shape{dim, 1})
	moe.Experts[0].Down.Out = 1<<20 + 1
	if y, err := moe.Forward(ctx, x); err == nil || y != nil {
		t.Fatal("expected a weight-size error for the oversized top-1 expert")
	}
}
