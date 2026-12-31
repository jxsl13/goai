package nlp

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Reconstruct the original objective from all vocabulary rows. Compare
// every parameter, including the prompt embeddings and any latent markers.
func compareSupervisedLoss(t *testing.T, params []*tensor.Tensor, full, compact func(*backend.Context) (*tensor.Tensor, error)) {
	t.Helper()
	be, _ := backend.Get(backend.CPU)
	run := func(loss func(*backend.Context) (*tensor.Tensor, error)) []*tensor.Tensor {
		tape := autograd.NewTapeOn(be)
		y, err := loss(tape.Context())
		if err != nil {
			t.Fatal(err)
		}
		if err = tape.BackwardOnce(y, params); err != nil {
			t.Fatal(err)
		}
		result := []*tensor.Tensor{y}
		for _, p := range params {
			result = append(result, tape.Grad(p))
		}
		return result
	}
	a, b := run(full), run(compact)
	for i, x := range a {
		y := b[i]
		if x == nil || y == nil || !x.Shape().Equal(y.Shape()) {
			t.Fatalf("missing or misshaped tensor %d", i)
		}
		actual := y.Contiguous().Storage().F64()
		for k, v := range x.Contiguous().Storage().F64() {
			got := actual[k]
			if math.Float64bits(v) != math.Float64bits(got) {
				t.Fatalf("tensor %d element %d got %.17g want %.17g", i, k, got, v)
			}
		}
	}
}

func denseSelectedCE(ctx *backend.Context, logits *tensor.Tensor, positions, labels []int) (*tensor.Tensor, error) {
	ids := tensor.New(logits.Dtype(), tensor.Shape{len(positions)})
	targets := tensor.New(logits.Dtype(), ids.Shape())
	for i, pos := range positions {
		ids.SetF64(float64(pos), i)
		targets.SetF64(float64(labels[i]), i)
	}
	rows, err := exec1(ctx, backend.OpEmbed, nil, logits, ids)
	if err != nil {
		return nil, err
	}
	return nn.CrossEntropy(ctx, rows, targets)
}

func TestSupervisedDiffusionLoss(t *testing.T) {
	m, err := NewDiffusionLM(DiffusionLMConfig{Vocab: 41, Dim: 8, Heads: 2, Layers: 1, Ctx: 8}, 71)
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int{1, 2, 3, 7, 3, 1, 2, 4}
	for _, positions := range [][]int{{0}, {2, 5, 7}, {0, 1, 2, 3, 4, 5, 6, 7}} {
		t.Run(fmt.Sprint(positions), func(t *testing.T) {
			corrupted := append([]int(nil), tokens...)
			labels := make([]int, len(positions))
			for i, pos := range positions {
				corrupted[pos] = m.MaskID()
				labels[i] = tokens[pos]
			}
			const level = 0.37
			compareSupervisedLoss(t, m.Params(), func(ctx *backend.Context) (*tensor.Tensor, error) {
				logits, err := m.Forward(ctx, corrupted)
				if err != nil {
					return nil, err
				}
				loss, err := denseSelectedCE(ctx, logits, positions, labels)
				if err != nil {
					return nil, err
				}
				return exec1(ctx, backend.OpAXPY, backend.AXPYAttrs{Alpha: float64(len(labels)) / (float64(len(tokens)) * level)}, loss, tensor.New(loss.Dtype(), tensor.Shape{}))
			}, func(ctx *backend.Context) (*tensor.Tensor, error) { return m.MaskedLoss(ctx, corrupted, tokens, level) })
		})
	}
}

func TestSupervisedCoconutLoss(t *testing.T) {
	m, err := NewCoconut(CoconutConfig{Vocab: 41, Dim: 8, Heads: 2, Layers: 1, Ctx: 16}, 71, WithCoconutMarkers())
	if err != nil {
		t.Fatal(err)
	}
	question, chain, answer := []int{1, 2, 3, 1}, [][]int{{4, 7}, {9}}, []int{12}
	for stage := range 3 {
		t.Run(fmt.Sprint(stage), func(t *testing.T) {
			compareSupervisedLoss(t, m.Params(), func(ctx *backend.Context) (*tensor.Tensor, error) {
				x, pos, err := m.latentPrefix(ctx, question, stage)
				if err != nil {
					return nil, err
				}
				var suffix []int
				for _, step := range chain[stage:] {
					suffix = append(suffix, step...)
				}
				suffix = append(suffix, answer...)
				if len(suffix) > 1 {
					extra, err := m.embedTokensAt(ctx, suffix[:len(suffix)-1], pos)
					if err != nil {
						return nil, err
					}
					x, err = exec1(ctx, backend.OpConcat, backend.ConcatAttrs{Axis: 0}, x, extra)
					if err != nil {
						return nil, err
					}
				}
				logits, err := m.GPT.ForwardFromEmbed(ctx, x)
				if err != nil {
					return nil, err
				}
				positions := make([]int, len(suffix))
				for i := range positions {
					positions[i] = pos + i - 1
				}
				return denseSelectedCE(ctx, logits, positions, suffix)
			}, func(ctx *backend.Context) (*tensor.Tensor, error) {
				return m.CurriculumLoss(ctx, question, chain, answer, stage)
			})
		})
	}
}
