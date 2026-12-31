package autograd_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// A directional check over the complete gradient of each operand, including
// the first and last rows of a reverse scan and an expanded value head.
func TestRetentionScanGradient(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU unavailable")
	}
	const l, k, v = 257, 16, 24
	matrix := func(width, period int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{l, width})
		for j := range x.Numel() {
			x.Storage().F32()[j] = float32(j*43%period-period/2) / 256
		}
		return x
	}
	in := []*tensor.Tensor{matrix(k, 71), matrix(k, 67), matrix(v, 89)}
	seed := matrix(v, 97)
	tape := autograd.NewTapeOn(cpu)
	y, err := nn.Retention(tape.Context(), in[0], in[1], in[2], 0.97)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.BackwardOnceGrad(y, seed, in); err != nil {
		t.Fatal(err)
	}
	// Use the independent FP64 pairwise kernel for the finite differences.
	ref := backend.NewContext().WithBackend(backend.Reference())
	wide := []*tensor.Tensor{in[0].Cast(tensor.F64), in[1].Cast(tensor.F64), in[2].Cast(tensor.F64)}
	for i, x := range in {
		direction := matrix(x.Shape()[1], 107).Storage().F32()
		var analytic float64
		for j, dx := range tape.Grad(x).Storage().F32() {
			analytic += float64(dx) * float64(direction[j])
		}
		eval := func(h float64) float64 {
			for j, z := range x.Storage().F32() {
				wide[i].Storage().F64()[j] = float64(z) + h*float64(direction[j])
			}
			out, err := nn.Retention(ref, wide[0], wide[1], wide[2], 0.97)
			if err != nil {
				t.Fatal(err)
			}
			var loss float64
			for j, z := range out.Storage().F64() {
				loss += z * float64(seed.Storage().F32()[j])
			}
			return loss
		}
		const h = 1e-4
		numerical := (eval(h) - eval(-h)) / (2 * h)
		wide[i] = x.Cast(tensor.F64)
		if !(math.Abs(numerical-analytic) <= 1e-6*math.Max(1, math.Abs(numerical))) {
			t.Fatalf("input %d derivative %g, numerical %g", i, analytic, numerical)
		}
	}
}
