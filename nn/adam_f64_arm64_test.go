package nn

import (
	"math"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestAdamF64MomentsNEONBits(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			for _, size := range []int{63, 64, 129} {
				t.Run(strconv.Itoa(size), func(t *testing.T) {
					p, g := tensor.New(dtype, tensor.Shape{size}), tensor.New(dtype, tensor.Shape{size})
					// Disjoint views of one storage select the existing typed scalar
					// path, including the compiler's choice of fused operations.
					backing := tensor.New(dtype, tensor.Shape{2 * size})
					reference, err := backing.Slice(0, 0, size)
					if err != nil {
						t.Fatal(err)
					}
					referenceGrad, err := backing.Slice(0, size, 2*size)
					if err != nil {
						t.Fatal(err)
					}
					for i := range size {
						value := float64(i*19%137-68) / 23
						p.SetF64(value, i)
						reference.SetF64(value, i)
					}
					opt := NewAdamW([]*tensor.Tensor{p}, 0.007, 0.095)
					serial := NewAdamW([]*tensor.Tensor{reference}, 0.007, 0.095)
					opt.Beta1, opt.Beta2, opt.Eps = 0.87, 0.96, 3e-7
					serial.Beta1, serial.Beta2, serial.Eps = opt.Beta1, opt.Beta2, opt.Eps
					for step := 1; step <= 5; step++ {
						for i := range size {
							g.SetF64(float64((i+step*13)*29%113-56)/31, i)
						}
						g.SetF64(-math.SmallestNonzeroFloat32, 1)
						if step == 3 {
							g.SetF64(math.Float64frombits(0x7ff8000020000000), 17)
						}
						for i := range size {
							referenceGrad.SetF64(g.AtF64(i), i)
						}
						if err := serial.Step(func(*tensor.Tensor) *tensor.Tensor { return referenceGrad }); err != nil {
							t.Fatal(err)
						}
						if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
							t.Fatal(err)
						}
						for i := range size {
							got, want := p.AtF64(i), reference.AtF64(i)
							if math.Float64bits(got) != math.Float64bits(want) ||
								math.Float64bits(opt.m[0][i]) != math.Float64bits(serial.m[0][i]) ||
								math.Float64bits(opt.v[0][i]) != math.Float64bits(serial.v[0][i]) {
								t.Fatalf("step %d index %d: p,m,v=(%x,%x,%x), want (%x,%x,%x)", step, i,
									got, opt.m[0][i], opt.v[0][i], want, serial.m[0][i], serial.v[0][i])
							}
						}
					}
				})
			}
		})
	}
}
