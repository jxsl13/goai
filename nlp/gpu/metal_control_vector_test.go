//go:build darwin && cgo

package gpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// The batched Metal decoder adds direction i after layer i, as llama.cpp's
// control vectors: its logits match a CPU forward whose residual stream
// gets the same additions, for each row of a batch and in prefill.
func TestBatchedMetalControlVectorMatchesCPU(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2, Layers: 3, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 11)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 9))
	directions := make([][]float32, cfg.Layers+2) // entries past the last layer add nothing
	for layer := 1; layer < len(directions); layer++ {
		directions[layer] = make([]float32, cfg.Dim)
		for i := range directions[layer] {
			directions[layer][i] = float32(rng.NormFloat64() * 0.5)
		}
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	raw := mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.F16 })

	prompts := [][]int32{{3, 17, 42, 9, 77, 5}, {8, 1, 64, 33, 2, 90}}
	// want[row][step] from the CPU model with the directions injected.
	want := make([][][]float64, len(prompts))
	for row, prompt := range prompts {
		tokens := make([]int, len(prompt))
		for i, id := range prompt {
			tokens[i] = int(id)
		}
		hidden, err := model.ForwardResiduals(backend.NewContext(), tokens, func(layer int, h *tensor.Tensor) {
			block := layer - 1 // the residual after block layer-1
			if block < 1 || block >= cfg.Layers {
				return
			}
			x := h.Storage().F64()
			for p := range len(tokens) {
				for j, v := range directions[block] {
					x[p*cfg.Dim+j] += float64(v)
				}
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		h, out := hidden.Storage().F64(), model.Out.Storage().F64()
		for p := range tokens {
			logits := make([]float64, cfg.Vocab)
			for v := range logits {
				for j := range cfg.Dim {
					logits[v] += h[p*cfg.Dim+j] * out[j*cfg.Vocab+v]
				}
			}
			want[row] = append(want[row], logits)
		}
	}

	for _, prefill := range []bool{false, true} {
		run := stepLogits
		if prefill {
			run = prefillLogits
		}
		steered, err := NewBatchedQuantMetalFromGGUF(raw, len(prompts), 64, WithMetalControlVector(directions))
		if err != nil {
			t.Fatal(err)
		}
		plain, err := NewBatchedQuantMetalFromGGUF(raw, len(prompts), 64)
		if err != nil {
			t.Fatal(err)
		}
		seqs := func(d gpudecode.BatchedLlama) []gpudecode.BatchSequence {
			return []gpudecode.BatchSequence{d.NewSequence(), d.NewSequence()}
		}
		got, base := run(t, steered, seqs(steered), prompts), run(t, plain, seqs(plain), prompts)
		steered.Close()
		plain.Close()
		first := 0
		if prefill {
			first = len(prompts[0]) - 1 // prefill returns only the last step
		}
		diff, moved, scale := 0.0, 0.0, 0.0
		for s := range got {
			for row := range prompts {
				for v, w := range want[row][first+s] {
					diff = max(diff, math.Abs(float64(got[s][row][v])-w))
					moved = max(moved, math.Abs(float64(base[s][row][v])-w))
					scale = max(scale, math.Abs(w))
				}
			}
		}
		t.Logf("prefill=%v: max |Δlogit| %.2e vs CPU (scale %.2f), unsteered %.2e", prefill, diff, scale, moved)
		if diff > 5e-3*scale {
			t.Errorf("prefill=%v: steered logits differ from the CPU reference by %.3e", prefill, diff)
		}
		if moved < 20*diff {
			t.Errorf("prefill=%v: the control vector barely changes logits (%.3e vs %.3e)", prefill, moved, diff)
		}
	}

	zero, err := NewBatchedQuantMetalFromGGUF(raw, 1, 64, WithMetalControlVector([][]float32{nil, make([]float32, 3)}))
	if err != nil {
		t.Fatalf("an all-zero direction of the wrong width should add nothing: %v", err)
	}
	zero.Close()
	if _, err := NewBatchedQuantMetalFromGGUF(raw, 1, 64, WithMetalControlVector([][]float32{nil, {1, 2, 3}})); err == nil {
		t.Fatal("accepted a direction of the wrong width")
	}
}

func TestControlVectorMemory(t *testing.T) {
	raw := mappedLlamaFixture(t)
	base, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	dir := make([]float32, 256)
	dir[0] = 1
	// Layer 2 is beyond the two-layer model, and layer 0 is inactive.
	got, err := ProfileGGUF(raw, WithMetalControlVector([][]float32{{0}, dir, dir}))
	if err != nil {
		t.Fatal(err)
	}
	if got.Weights-base.Weights != 1024 || got.MetalWeights-base.MetalWeights != 1024 {
		t.Fatalf("added %d model bytes and %d Metal bytes", got.Weights-base.Weights, got.MetalWeights-base.MetalWeights)
	}
	if _, err := ProfileGGUF(raw, WithMetalControlVector([][]float32{nil, {1}})); err == nil {
		t.Fatal("planner accepted a wrong-width control vector")
	}
}
