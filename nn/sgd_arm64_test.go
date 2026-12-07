package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSGDNEONParameterAndVelocityBits(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, momentum := range []float64{0, 0.9} {
			for _, size := range []int{63, 64, 129} {
				t.Run(fmt.Sprintf("%s/momentum=%g/length=%d", dtype, momentum, size), func(t *testing.T) {
					p, g := tensor.New(dtype, tensor.Shape{size}), tensor.New(dtype, tensor.Shape{size})
					// Disjoint views of one storage select the typed scalar route.
					backing := tensor.New(dtype, tensor.Shape{2 * size})
					want, err := backing.Slice(0, 0, size)
					if err != nil {
						t.Fatal(err)
					}
					scalarGrad, err := backing.Slice(0, size, 2*size)
					if err != nil {
						t.Fatal(err)
					}
					for i := range size {
						value := float64(i*19%137-68) / 23
						p.SetF64(value, i)
						want.SetF64(value, i)
					}
					opt := NewSGD([]*tensor.Tensor{p}, 0.017, momentum)
					scalar := NewSGD([]*tensor.Tensor{want}, opt.LR, momentum)
					for step := 1; step <= 5; step++ {
						for i := range size {
							g.SetF64(float64((i+step*13)*29%113-56)/31, i)
						}
						g.SetF64(-math.SmallestNonzeroFloat32, 1)
						g.SetF64(math.Copysign(0, -1), 2)
						if step == 3 {
							g.SetF64(math.Float64frombits(0x7ff8000020000000), 17)
						}
						for i := range size {
							scalarGrad.SetF64(g.AtF64(i), i)
						}
						if err := scalar.Step(func(*tensor.Tensor) *tensor.Tensor { return scalarGrad }); err != nil {
							t.Fatal(err)
						}
						if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
							t.Fatal(err)
						}
						for i := range size {
							checkSGDBits(t, "parameter", step, i, p.AtF64(i), want.AtF64(i))
							if momentum != 0 {
								checkSGDBits(t, "velocity", step, i, opt.vel[0][i], scalar.vel[0][i])
							}
						}
					}
				})
			}
		}
	}
}

func checkSGDBits(t *testing.T, name string, step, index int, got, want float64) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s step %d element %d = %x, want %x", name, step, index, got, want)
	}
}
