package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A transposed parameter keeps the scalar implementation as the oracle.
// Compare both optimizer sequences, the second moment and both visible points.
func TestScheduleFreeMixedViews(t *testing.T) {
	for _, adam := range []bool{false, true} {
		for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
			t.Run(fmt.Sprintf("adam=%t/%v", adam, dt), func(t *testing.T) {
				const rows, cols = 513, 517
				raw := tensor.New(dt, tensor.Shape{rows + 2, cols})
				raw.SetF64(17, 0, 0)
				raw.SetF64(-5, rows+1, cols-1)
				p, err := raw.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				transposed := func(d tensor.Dtype) *tensor.Tensor {
					x, err := tensor.New(d, tensor.Shape{cols, rows}).Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
					return x
				}
				ref := transposed(dt)
				for i := range rows {
					for j := range cols {
						val := float64((i*cols+j)%251-125) / 256
						p.SetF64(val, i, j)
						ref.SetF64(val, i, j)
					}
				}
				build := func(x *tensor.Tensor) *ScheduleFree {
					return newScheduleFree([]*tensor.Tensor{x}, .003, adam, []ScheduleFreeOption{WithScheduleFreeBeta(.83), WithScheduleFreeWarmup(3), WithScheduleFreeWeightDecay(.07)})
				}
				a, b := build(p), build(ref)
				check := func(step int) {
					t.Helper()
					for k := range a.z[0] {
						if math.Float64bits(a.z[0][k]) != math.Float64bits(b.z[0][k]) || math.Float64bits(a.x[0][k]) != math.Float64bits(b.x[0][k]) ||
							adam && math.Float64bits(a.v[0][k]) != math.Float64bits(b.v[0][k]) {
							t.Fatalf("step %d state %d differs", step, k)
						}
						i, j := k/cols, k%cols
						if math.Float64bits(p.AtF64(i, j)) != math.Float64bits(ref.AtF64(i, j)) {
							t.Fatalf("step %d eval=%t parameter %d differs", step, a.inEvalMode, k)
						}
					}
				}
				check(0)
				for step, gd := range []tensor.Dtype{tensor.F64, tensor.F16, tensor.F32, tensor.BF16, dt} {
					grad := tensor.New(gd, p.Shape())
					if step%2 == 1 {
						grad = transposed(gd)
					}
					for i := range rows {
						for j := range cols {
							grad.SetF64(float64((i*cols+j+step)%239-119)/1024, i, j)
						}
					}
					fn := func(*tensor.Tensor) *tensor.Tensor { return grad }
					if err := a.Step(fn); err != nil {
						t.Fatal(err)
					}
					if err := b.Step(fn); err != nil {
						t.Fatal(err)
					}
					check(step + 1)
					a.Eval()
					b.Eval()
					check(step + 1)
					a.Train()
					b.Train()
					check(step + 1)
				}
				if raw.AtF64(0, 0) != 17 || raw.AtF64(rows+1, cols-1) != -5 {
					t.Fatal("overwrote padding")
				}
			})
		}
	}
}

// A shifted gradient observes each preceding parameter store. The scalar
// walk is required even if WrapFloat32 created separate Storage objects.
func TestScheduleFreeOverlappingViews(t *testing.T) {
	const n = 1 << 16
	data := make([]float32, n+1)
	for i := range data {
		data[i] = float32(i%17 + 1)
	}
	p := tensor.WrapFloat32(tensor.Shape{n}, data[1:])
	g := tensor.WrapFloat32(tensor.Shape{n}, data[:n])
	s := NewScheduleFreeSGD([]*tensor.Tensor{p}, .5, WithScheduleFreeBeta(0))
	if err := s.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
		t.Fatal(err)
	}
	prev := data[0]
	for i := range n {
		want := float32((i+1)%17+1) - .5*prev
		if got := data[i+1]; got != want {
			t.Fatalf("parameter %d got %g want %g", i, got, want)
		}
		prev = want
	}
}
