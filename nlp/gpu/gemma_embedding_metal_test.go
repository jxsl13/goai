//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"testing"

	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func TestEmbeddingGemmaMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw := testutil.GemmaEmbeddingFixture()
	if _, err := NewMetalFromGGUF(raw, 128); err == nil {
		t.Fatal("encoder registered as a decoder")
	}
	if _, err := NewMetalEncoderFromGGUF(raw, 129); err == nil {
		t.Fatal("accepted oversized context")
	}
	enc, err := NewMetalEncoderFromGGUF(raw, 96)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Release()
	d := enc.(*gemmaEmbeddingMetal).decoder
	if d.logits != nil || d.out != nil {
		t.Fatal("encoder allocated a vocabulary head")
	}
	for _, b := range d.blocks {
		if b.kC != nil || b.vC != nil {
			t.Fatal("encoder allocated a decode cache")
		}
	}
	for _, seq := range [][]int{nil, {-1}, {32}, make([]int, 97)} {
		if _, err := enc.ForwardBatch([][]int{{1}, seq}); err == nil {
			t.Fatal("invalid batch accepted")
		}
	}
	checkGemmaEmbedding(t, raw, enc, []int{1, 8, 9, 17, 31, 32, 63, 64, 65, 96, 4})
	enc.Release()
	if _, err := enc.ForwardBatch([][]int{{1}}); err == nil {
		t.Fatal("released encoder accepted a request")
	}
}

func TestEmbeddingGemmaMetalCheckpoint(t *testing.T) {
	path := os.Getenv("GOAI_EMBEDDINGGEMMA_GGUF")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and GOAI_EMBEDDINGGEMMA_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	enc, err := NewMetalEncoderFromGGUF(raw, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Release()
	checkGemmaEmbedding(t, raw, enc, []int{4, 256, 257, 513, 1200, 4})
}

func checkGemmaEmbedding(t *testing.T, raw *gguf.RawFileHandle, enc Encoder, lengths []int) {
	t.Helper()
	cpu, err := nlp.NewQuantCPUEncoder(raw, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Release()
	sequences := make([][]int, len(lengths))
	for i, n := range lengths {
		tokens := make([]int, n)
		for j := range tokens {
			tokens[j] = (j*7 + i) % 31
		}
		sequences[i] = tokens
	}
	want, err := cpu.ForwardBatch(sequences)
	if err != nil {
		t.Fatal(err)
	}
	got, err := enc.ForwardBatch(sequences)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d sequences, want %d", len(got), len(want))
	}
	for i, y := range got {
		if len(y) != len(want[i]) {
			t.Fatalf("sequence %d: got %d values, want %d", i, len(y), len(want[i]))
		}
		var dot, a, b float64
		for j, x := range y {
			u, v := float64(x), float64(want[i][j])
			dot += u * v
			a += u * u
			b += v * v
		}
		cosine := dot / math.Sqrt(a*b)
		t.Logf("rows=%d cosine=%.9f", lengths[i], cosine)
		if !(cosine > 0.999) {
			t.Fatalf("sequence %d cosine %g", i, cosine)
		}
	}
}
