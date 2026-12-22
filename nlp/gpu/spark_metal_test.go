//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type sparkLogitCapture struct {
	logits [][]float64
	token  int
}

func (s *sparkLogitCapture) Sample(logits []float64) int {
	s.logits = append(s.logits, slices.Clone(logits))
	return s.token
}

func (s *sparkLogitCapture) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func TestMappedSparkMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	meta, tensors := testutil.SparkFixture(t, 256)
	raw := mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.Q8_0 })
	cpu, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	d, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.dk != 256 || d.kvStorage != kvF16 || d.table != nil || d.mappedEmbed.Shape == nil ||
		d.blocks[0].wqkv == nil || !d.ffnGeGLUTanh || d.eager == nil {
		t.Fatal("Spark did not use the mapped windowed decoder")
	}
	prompt := make([]int, 21)
	for i := range prompt {
		prompt[i] = (i*13 + 19) % d.Vocab()
	}
	capture := &sparkLogitCapture{token: 25}
	if _, err := cpu.Generate(prompt, 2, capture); err != nil {
		t.Fatal(err)
	}

	if _, err := d.StepNLast(prompt[:7], 0); err != nil {
		t.Fatal(err)
	}
	prefill, err := d.StepNLast(prompt[7:], 7)
	if err != nil {
		t.Fatal(err)
	}
	decode, err := d.Step(capture.token, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range [][]float32{prefill, decode} {
		for j, want := range capture.logits[i] {
			if delta := math.Abs(float64(got[j]) - want); !(delta < 0.008*max(1, math.Abs(want))) {
				t.Fatalf("stage %d logit %d: Metal=%g CPU=%g", i, j, got[j], want)
			}
		}
	}
}
