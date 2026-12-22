//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type nemotronLogitCapture struct {
	rows [][]float64
	next int
}

func (s *nemotronLogitCapture) Sample(logits []float64) int {
	s.rows = append(s.rows, slices.Clone(logits))
	return s.next
}

func (s *nemotronLogitCapture) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func TestMappedNemotronHMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := testutil.NemotronHFixture(t)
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
	if d.dk != 64 || d.kvStorage != kvF16 || d.table != nil || d.mappedEmbed.Shape == nil || d.eager == nil {
		t.Fatal("Nemotron-H did not use the mapped hybrid Metal decoder")
	}
	prompt := []int{1, 3, 8, 7, 11, 23, 16, 5, 6, 9}
	capture := &nemotronLogitCapture{next: 25}
	if _, err := cpu.Generate(prompt, 2, capture); err != nil {
		t.Fatal(err)
	}
	if _, err := d.StepNLast(prompt[:4], 0); err != nil {
		t.Fatal(err)
	}
	prefill, err := d.StepNLast(prompt[4:], 4)
	if err != nil {
		t.Fatal(err)
	}
	decode, err := d.Step(capture.next, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	restart, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range [][]float32{prefill, decode, restart} {
		for j, want := range capture.rows[i%2] {
			if delta := math.Abs(float64(got[j]) - want); !(delta < 0.006*max(1, math.Abs(want))) {
				t.Fatalf("stage %d logit %d: Metal=%g CPU=%g", i, j, got[j], want)
			}
		}
	}
}
