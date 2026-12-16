//go:build darwin && cgo

package gpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func TestCausalEmbeddingChunks(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 128, Ctx: 640, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 11)
	if err != nil {
		t.Fatal(err)
	}
	q, err := nlp.QuantizeLlama(m, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	d, err := NewQuantMetal(q)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	prompt := make([]int, 526)
	for i := range prompt {
		prompt[i] = (i*19 + 3) % 128
	}
	ref, err := d.Generate(prompt, 3, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	for _, span := range [][2]int{{0, 526}, {4, 516}, {509, 512}, {512, 522}, {515, 526}} {
		lo, hi := span[0], span[1]
		rows := tensor.New(tensor.F32, tensor.Shape{hi - lo, 128})
		for i, id := range prompt[lo:hi] {
			copy(rows.Storage().F32()[128*i:][:128], q.TokEmb.Storage().F32()[128*id:][:128])
		}
		got, err := GenerateWithEmbeddings(d, prompt[:lo], prompt[hi:], rows, 3, nil)
		if err != nil || !slices.Equal(got, ref[len(prompt):]) {
			t.Fatalf("span %v: got %v, %v; want %v", span, got, err, ref[len(prompt):])
		}
	}
}
