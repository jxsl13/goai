package nlp

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/tensor"
)

func TestNemotronGroupedMixerNorm(t *testing.T) {
	b := QuantMamba2Mixer{Intermediate: 4, normGroups: 2, Eps: 1e-5,
		NormW: tensor.WrapFloat32(tensor.Shape{4}, []float32{1, 2, -1, 3})}
	y, z := []float64{2, 4, 30, -10}, []float64{1, 1, 1, 1}
	x := make([]float32, len(y))
	b.gatedRMSNorm(x, y, z, make([]float64, 4), make([]float64, 4))
	activation := 1 / (1 + math.Exp(-1.0))
	for i, gain := range []float64{1, 2, -1, 3} {
		a, v := y[i/2*2]*activation, y[i/2*2+1]*activation
		want := gain * y[i] * activation / math.Sqrt((a*a+v*v)/2+b.Eps)
		if delta := math.Abs(float64(x[i]) - want); !(delta < 1e-6) {
			t.Fatalf("grouped feature %d is %g, want %g", i, x[i], want)
		}
	}
}

func TestNemotronHybridGGUF(t *testing.T) {
	raw := testutil.NemotronHFixture(t)
	model, err := loadQuantNemotronH(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if model.layers[0].mixer.normGroups != 2 || model.layers[1].attention == nil || model.layers[2].moe == nil {
		t.Fatal("the model did not dispatch all three hybrid blocks")
	}
	state := model.newState()
	ctx := NewQuantProjectionContext(model.head)
	for i, tok := range []int{1, 3, 8, 7} {
		logits, err := model.decode(ctx, state, tok, i == 3)
		if err != nil {
			t.Fatal(err)
		}
		if i == 3 {
			for j, v := range rowLogits(logits) {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("nonfinite logit %d: %g", j, v)
				}
			}
		}
	}
	if state.kv.K[1].Shape()[0] != 4 || state.kv.K[0] != nil || state.kv.K[2] != nil {
		t.Fatal("KV cache was not restricted to the attention layer")
	}
	if !slices.ContainsFunc(state.mix[0].H, func(x float64) bool { return x != 0 }) {
		t.Fatal("recurrent state did not advance")
	}
	prompt := []int{1, 3, 8, 7}
	one, err := model.Generate(prompt, 3, Greedy())
	if err != nil {
		t.Fatal(err)
	}
	two, err := model.Generate(prompt, 3, Greedy())
	if err != nil || len(one) != 7 || !slices.Equal(one, two) {
		t.Fatalf("hybrid generation was not repeatable: %v %v %v", one, two, err)
	}
}

func TestDenseNemotronHDispatch(t *testing.T) {
	raw := testutil.DenseNemotronHFixture(t)
	model, err := QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	m, ok := model.(*quantNemotronH)
	if !ok || len(m.layers) != 3 {
		t.Fatalf("unexpected dense decoder %T", model)
	}
	a := m.layers[1].attention
	if m.layers[0].mixer == nil || a == nil || a.packed != nil || a.qkv.Wq == nil || m.layers[2].ffn == nil || m.layers[2].moe != nil {
		t.Fatal("missing recurrent, separate attention or dense FFN layer")
	}
	prompt := []int{1, 3, 7, 5}
	out, err := model.Generate(prompt, 3, Greedy())
	if err != nil || len(out) != len(prompt)+3 || !slices.Equal(out[:len(prompt)], prompt) {
		t.Fatalf("dense generation: %v, %v", out, err)
	}
}

func TestDenseNemotronHRejectsMalformedLayers(t *testing.T) {
	for _, name := range []string{"wrong prefix", "truncated layer list", "missing key", "missing dense projection"} {
		t.Run(name, func(t *testing.T) {
			raw := testutil.DenseNemotronHFixture(t)
			switch name {
			case "wrong prefix":
				raw.Metadata[ggufArch] = "nemotron_h_moe"
			case "truncated layer list":
				raw.Metadata["nemotron_h.feed_forward_length"] = []any{uint32(0)}
			case "missing key":
				delete(raw.Tensors, "blk.1.attn_k.weight")
			case "missing dense projection":
				delete(raw.Tensors, "blk.2.ffn_up.weight")
			}
			if model, err := QuantModelFromGGUF(raw); err == nil {
				model.Close()
				t.Fatal("accepted malformed checkpoint")
			}
		})
	}
}
