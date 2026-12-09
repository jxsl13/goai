package llamagpu_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/llamagpu"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// constantStepper always predicts the second token in a two-token vocabulary.
type constantStepper struct{}

func (constantStepper) Vocab() int                       { return 2 }
func (constantStepper) Ctx() int                         { return 16 }
func (constantStepper) Step(int, int) ([]float32, error) { return []float32{0, 1}, nil }
func (s constantStepper) StepN(tokens []int, _ int) ([]float32, error) {
	out := make([]float32, len(tokens)*s.Vocab())
	for i := range tokens {
		out[i*s.Vocab()+1] = 1
	}
	return out, nil
}
func (s constantStepper) StepNLast([]int, int) ([]float32, error) { return s.Step(0, 0) }

func Example() {
	// A stepper used by an existing application can be passed directly to the new package.
	var target llamagpu.Stepper = constantStepper{}
	out, _, err := gpu.PromptLookupGenerate(target, []int{0}, 3, 2, 2, nlp.NewSampler(1, nlp.WithTemperature(0)), 1)
	fmt.Println(out, err)
	// Output: [0 1 1 1] <nil>
}

func TestLegacyGeneration(t *testing.T) {
	var target gpu.Stepper = constantStepper{}
	old, oldStats, err := llamagpu.SpeculativeGenerate(target, target, []int{0}, 4, 2, nlp.NewSampler(1, nlp.WithTemperature(0)), 7)
	if err != nil {
		t.Fatal(err)
	}
	want, stats, err := gpu.SpeculativeGenerate(target, target, []int{0}, 4, 2, nlp.NewSampler(1, nlp.WithTemperature(0)), 7)
	if err != nil || !slices.Equal(old, want) || oldStats != stats {
		t.Fatalf("legacy result %v %+v, canonical result %v %+v, error %v", old, oldStats, want, stats, err)
	}
}
