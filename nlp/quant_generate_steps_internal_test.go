package nlp

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantGenerateStepSchedule(t *testing.T) {
	for _, tc := range []struct {
		name   string
		budget int
		stop   []GenerateOption
		want   []bool
	}{
		{"no output", 0, nil, []bool{false, false, false}},
		{"one", 1, nil, []bool{false, false, true}},
		{"continuation", 3, nil, []bool{false, false, true, true, true}},
		{"eos", 3, []GenerateOption{WithEOS(1)}, []bool{false, false, true}},
		{"callback", 3, []GenerateOption{WithTokenCallback(func(int) bool { return true })}, []bool{false, false, true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls []bool
			step := func(_ *backend.Context, _ *int, token, pos int, wantLogits bool) (*tensor.Tensor, error) {
				if pos != len(calls) {
					t.Fatalf("position %d after %d calls", pos, len(calls))
				}
				calls = append(calls, wantLogits)
				if !wantLogits {
					return nil, nil
				}
				return tensor.WrapFloat32(tensor.Shape{1, 2}, []float32{0, 1}), nil
			}
			out, err := generateQuantSteps([]int{0, 1, 0}, tc.budget, 2, Greedy(), tc.stop, func() *int { return new(int) }, step)
			if err != nil {
				t.Fatal(err)
			}
			outputs := 0
			for _, want := range tc.want {
				if want {
					outputs++
				}
			}
			if !slices.Equal(calls, tc.want) || len(out) != 3+outputs {
				t.Fatalf("calls %v, output %v", calls, out)
			}
		})
	}
}
