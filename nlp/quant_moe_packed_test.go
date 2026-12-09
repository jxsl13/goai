//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package nlp_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantMoEPackedRowMatchesOperators(t *testing.T) {
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("packed CPU backend unavailable")
	}
	old := backend.Preference()
	backend.SetPreference(backend.CPUQ8K, backend.CPU, backend.Ref)
	t.Cleanup(func() { backend.SetPreference(old...) })
	const dim = 256
	m, err := nlp.NewMixtral(nlp.MixtralConfig{Vocab: 64, Ctx: 16, Dim: dim, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: dim, Experts: 3, TopK: 2, Eps: 1e-5, RopeBase: 10000}, 71)
	if err != nil {
		t.Fatal(err)
	}
	q, err := nlp.QuantizeMixtral(m, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { q.Close() })
	moe := q.Blocks[0].MoE
	x := tensor.New(tensor.F32, tensor.Shape{1, dim})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) / 8))
	}
	ctx := backend.NewContext().WithBackend(b)
	scores, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x, moe.Router}, nil)
	if err != nil {
		t.Fatal(err)
	}
	got, used, err := nn.TryQuantMoERow(ctx, x, scores[0], moe.Experts, moe.TopK)
	if err != nil || !used {
		t.Fatalf("packed expert route used=%v, err=%v", used, err)
	}
	want, err := moe.Forward(ctx.WithOpBackend(backend.OpMul, backend.CPU), x)
	if err != nil {
		t.Fatal(err)
	}
	bitsEqualTensor(t, "packed expert mixture", got, want)
}
