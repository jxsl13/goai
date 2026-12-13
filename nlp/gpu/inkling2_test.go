//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/internal/inkling2test"
)

type inklingLogitProbe struct{ last []float64 }

func (p *inklingLogitProbe) Sample(logits []float64) int { return p.SampleWithHistory(logits, nil) }
func (p *inklingLogitProbe) SampleWithHistory(logits []float64, _ []int) int {
	p.last = append(p.last[:0], logits...)
	return nlp.Greedy().SampleWithHistory(logits, nil)
}

func TestInkling2MetalDispatchCPUParity(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := inkling2test.Fixture(t, true)
	cpu, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	gpu, err := NewMetalFromGGUF(raw, 12)
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Release()
	prompt := []int{1, 7, 3, 14, 2, 9}
	logits, err := gpu.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if gpu.Ctx() != 12 || len(logits) != len(prompt)*24 {
		t.Fatalf("unexpected context or logits: %d / %d", gpu.Ctx(), len(logits))
	}
	var maxError float64
	for i := range prompt {
		var probe inklingLogitProbe
		want, err := cpu.Generate(prompt[:i+1], 1, &probe)
		if err != nil {
			t.Fatal(err)
		}
		got := logits[24*i:][:24]
		best := 0
		for j, v := range got {
			if v > got[best] {
				best = j
			}
			diff := math.Abs(float64(v)-probe.last[j]) / max(1, math.Abs(probe.last[j]))
			maxError = max(maxError, diff)
			if !(diff <= 2e-3) {
				t.Fatalf("prefix %d token %d Metal=%g CPU=%g normalized error=%g", i+1, j, v, probe.last[j], diff)
			}
		}
		if best != want[len(want)-1] {
			t.Fatalf("prefix %d selects Metal token %d vs CPU %d", i+1, best, want[len(want)-1])
		}
	}
	t.Logf("all %d logits match; maximum normalized error %g", len(logits), maxError)
	if _, err := gpu.Step(2, 1); err == nil {
		t.Fatal("an out-of-order decode accepted old convolution and KV state")
	}
	want, err := cpu.Generate(prompt, 2, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	got, err := gpu.Generate(prompt, 2, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("Metal generated %v, CPU generated %v", got, want)
	}
}
