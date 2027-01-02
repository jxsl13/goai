package nn_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func checkSoupMean(t *testing.T, models [][]*tensor.Tensor, which []int, got []*tensor.Tensor) {
	t.Helper()
	if len(got) != len(models[0]) {
		t.Fatal("wrong parameter count")
	}
	for k, p := range models[0] {
		want := tensor.New(p.Dtype(), p.Shape())
		if got[k].Dtype() != p.Dtype() || !got[k].Shape().Equal(p.Shape()) || !got[k].IsContiguous() {
			t.Fatal("incorrect output layout")
		}
		inv := 1 / float64(len(which))
		for j := range p.Numel() {
			idx := tensor.Unravel(j, p.Shape())
			sum := 0.
			for _, m := range which {
				sum += models[m][k].AtF64(idx...)
			}
			want.SetF64(sum*inv, idx...)
			a, b := got[k].AtF64(idx...), want.AtF64(idx...)
			if math.Float64bits(a) != math.Float64bits(b) {
				t.Fatalf("models %v param %d element %d got %x want %x", which, k, j, math.Float64bits(a), math.Float64bits(b))
			}
		}
	}
}

func TestSoupCandidateIsolation(t *testing.T) {
	models := make([][]*tensor.Tensor, 9)
	for m := range models {
		for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
			p, err := tensor.Randn(dt, uint64(m+10), tensor.Shape{20, 131}).Slice(0, 1, 20)
			if err != nil {
				t.Fatal(err)
			}
			if m%2 != 0 {
				p, err = tensor.Randn(dt, uint64(m+15), tensor.Shape{131, 19}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
			}
			p.SetF64(math.Copysign(0, -1), 0, 1)
			models[m] = append(models[m], p)
		}
		cube, err := tensor.Randn(tensor.F32, uint64(m+5), tensor.Shape{5, 7, 9}).Transpose(1, 2)
		if err != nil {
			t.Fatal(err)
		}
		models[m] = append(models[m], cube)
	}
	uniform, err := nn.UniformSoup(models)
	if err != nil {
		t.Fatal(err)
	}
	checkSoupMean(t, models, []int{0, 1, 2, 3, 4, 5, 6, 7, 8}, uniform)
	order := []int{3, 5, 2, 1, 6, 0, 4, 7, 8}
	for _, ratings := range [][]float64{{3, 2, 3, 4, 1, 4, 4, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 1}, {5, 4, 4, 4, 4, 4, 4, 4, 4}} {
		var accepted []int
		var retained []*tensor.Tensor
		best := math.Inf(-1)
		calls := 0
		got, chosen, err := nn.GreedySoup(models, []float64{2, 3, 4, 5, 2, 5, 3, 1, 0}, func(candidate []*tensor.Tensor) float64 {
			trial := append(accepted, order[calls])
			checkSoupMean(t, models, trial, candidate)
			score := ratings[calls]
			if score >= best {
				best = score
				accepted = trial
			}
			candidate[0].SetF64(float64(100+calls), 0, 0)
			retained = append(retained, candidate[0])
			calls++
			return score
		})
		if err != nil || calls != len(models) || !slices.Equal(chosen, accepted) {
			t.Fatalf("chosen %v want %v calls %d err %v", chosen, accepted, calls, err)
		}
		checkSoupMean(t, models, accepted, got)
		for i, p := range retained {
			if p.AtF64(0, 0) != float64(100+i) {
				t.Fatal("candidate storage reused")
			}
		}
	}
}

func TestSoupLargeMean(t *testing.T) {
	models := make([][]*tensor.Tensor, 5)
	for i := range models {
		models[i] = []*tensor.Tensor{tensor.Randn(tensor.BF16, uint64(i), tensor.Shape{517, 513})}
	}
	calls := 0
	got, _, err := nn.GreedySoup(models, make([]float64, 5), func([]*tensor.Tensor) float64 {
		calls++
		if calls == 4 {
			return 0
		}
		return 1
	})
	if err != nil {
		t.Fatal(err)
	}
	checkSoupMean(t, models, []int{0, 1, 2, 4}, got)
}
