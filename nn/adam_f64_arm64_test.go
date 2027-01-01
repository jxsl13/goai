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

// Compare mixed storage with the original accessor arithmetic. Check
// the hidden FP64 moments even when the visible half weight is unchanged.
func TestAdamMixedEightLanes(t *testing.T) {
	for _, tc := range [][2]tensor.Dtype{
		{tensor.F16, tensor.F16}, {tensor.F16, tensor.F32},
		{tensor.BF16, tensor.BF16}, {tensor.BF16, tensor.F32},
		{tensor.F32, tensor.BF16}, {tensor.F32, tensor.F16}, {tensor.F64, tensor.BF16},
	} {
		for _, n := range []int{63, 64, 71, 4095, 4096, 4097, 8207} {
			raw := tensor.New(tc[0], tensor.Shape{n + 2})
			p, err := raw.Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			g, err := tensor.New(tc[1], tensor.Shape{n + 2}).Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			want := tensor.New(tc[0], tensor.Shape{n})
			for i := range n {
				x := math.Sin(float64(i) * .07)
				p.SetF64(x, i)
				want.SetF64(x, i)
			}
			opt := NewAdamW([]*tensor.Tensor{p}, .017, .09)
			opt.Beta1, opt.Beta2, opt.Eps = .87, .96, 3e-7
			m, v := make([]float64, n), make([]float64, n)
			for k := 1; k <= 5; k++ {
				for i := range n {
					g.SetF64(math.Cos(float64(i)*.17+float64(k))*.7, i)
				}
				g.SetF64(math.Copysign(0, -1), 0)
				g.SetF64(0x1p-24, 1)
				if k == 3 {
					g.SetF64(math.NaN(), n-11)
				}
				if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					t.Fatal(err)
				}
				ic1 := 1 / (1 - math.Pow(opt.Beta1, float64(k)))
				ic2 := 1 / (1 - math.Pow(opt.Beta2, float64(k)))
				decay := 1 - opt.LR*opt.WeightDecay
				for i := range n {
					x := g.AtF64(i)
					m[i] = opt.Beta1*m[i] + float64((1-opt.Beta1)*x)
					v[i] = opt.Beta2*v[i] + float64((1-opt.Beta2)*x*x)
					want.SetF64(want.AtF64(i)*decay-opt.LR*(m[i]*ic1)/(math.Sqrt(v[i]*ic2)+opt.Eps), i)
					if math.Float64bits(p.AtF64(i)) != math.Float64bits(want.AtF64(i)) || math.Float64bits(opt.m[0][i]) != math.Float64bits(m[i]) || math.Float64bits(opt.v[0][i]) != math.Float64bits(v[i]) {
						t.Fatalf("%v n=%d step=%d index=%d got %x %x %x want %x %x %x", tc, n, k, i, p.AtF64(i), opt.m[0][i], opt.v[0][i], want.AtF64(i), m[i], v[i])
					}
				}
			}
			if raw.AtF64(0) != 0 || raw.AtF64(n+1) != 0 {
				t.Fatal("overwrote padding")
			}
		}
	}
}
