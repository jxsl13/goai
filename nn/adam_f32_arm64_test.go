package nn

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestAdamF32NEONStateBits(t *testing.T) {
	for _, size := range []int{63, 64, 65, 79, 129, 4095, 4096, 4097, 8207} {
		t.Run(strconv.Itoa(size), func(t *testing.T) {
			p := tensor.New(tensor.F32, tensor.Shape{size})
			g := tensor.New(tensor.F32, p.Shape())
			pf, gf := p.Storage().F32(), g.Storage().F32()
			for i := range pf {
				pf[i] = float32(i*19%137-68) / 23
			}
			opt := NewAdamWF32([]*tensor.Tensor{p}, 0.007, 0.095)
			opt.Beta1, opt.Beta2, opt.Eps = 0.87, 0.96, 3e-7
			want, m, v := slices.Clone(pf), make([]float32, size), make([]float32, size)
			for step := 1; step <= 5; step++ {
				for i := range gf {
					gf[i] = float32((i+step*13)*29%113-56) / 31
				}
				gf[1] = -math.SmallestNonzeroFloat32
				if step == 3 {
					gf[17] = math.Float32frombits(0x7fc00042)
				}
				referenceAdamF32(want, gf, m, v, opt, step)
				if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					t.Fatal(err)
				}
				matchAdamF32Bits(t, "parameter", pf, want)
				matchAdamF32Bits(t, "first moment", opt.m[0], m)
				matchAdamF32Bits(t, "second moment", opt.v[0], v)
			}
		})
	}
}

func TestAdamF32OverlappingViews(t *testing.T) {
	const size = 129
	parent := tensor.New(tensor.F32, tensor.Shape{size + 1})
	p, err := parent.Slice(0, 1, size+1)
	if err != nil {
		t.Fatal(err)
	}
	g, err := parent.Slice(0, 0, size)
	if err != nil {
		t.Fatal(err)
	}
	values := parent.Storage().F32()
	for i := range values {
		values[i] = float32(i*19%137-68) / 23
	}
	opt := NewAdamWF32([]*tensor.Tensor{p}, 0.007, 0.095)
	want, m, v := slices.Clone(values), make([]float32, size), make([]float32, size)
	referenceAdamF32(want[1:], want[:size], m, v, opt, 1)
	if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
		t.Fatal(err)
	}
	matchAdamF32Bits(t, "shared parameter and gradient storage", values, want)
}

func referenceAdamF32(p, g, m, v []float32, opt *AdamF32, step int) {
	b1, b2 := float32(opt.Beta1), float32(opt.Beta2)
	lr, eps := float32(opt.LR), float32(opt.Eps)
	ic1 := float32(1) / (float32(1) - float32(math.Pow(float64(b1), float64(step))))
	ic2 := float32(1) / (float32(1) - float32(math.Pow(float64(b2), float64(step))))
	decay := float32(1) - lr*float32(opt.WeightDecay)
	for i, gv := range g {
		m[i] = b1*m[i] + (float32(1)-b1)*gv
		v[i] = b2*v[i] + (float32(1)-b2)*gv*gv
		mh, vh := m[i]*ic1, v[i]*ic2
		p[i] = p[i]*decay - lr*mh/(float32(math.Sqrt(float64(vh)))+eps)
	}
}

func matchAdamF32Bits(t *testing.T, name string, got, want []float32) {
	t.Helper()
	for i, value := range got {
		if math.Float32bits(value) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d] = %08x, want %08x", name, i, math.Float32bits(value), math.Float32bits(want[i]))
		}
	}
}

// Two WrapFloat32 calls can create different Storage objects over
// overlapping rows. The update must observe prior writes in index order.
func TestAdamF32WrappedOverlap(t *testing.T) {
	for _, size := range []int{129, 1<<18 + 17} {
		values := make([]float32, size+1)
		for i := range values {
			values[i] = float32(i%251-125) / 257
		}
		shape := tensor.Shape{size}
		p := tensor.WrapFloat32(shape, values[1:])
		g := tensor.WrapFloat32(shape, values[:size])
		a := NewAdamWF32([]*tensor.Tensor{p}, .003, .01)
		want := slices.Clone(values)
		m, v := make([]float32, size), make([]float32, size)
		for step := 1; step <= 3; step++ {
			referenceAdamF32(want[1:], want[:size], m, v, a, step)
			if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
				t.Fatal(err)
			}
			matchAdamF32Bits(t, "overlap", values, want)
			matchAdamF32Bits(t, "m", a.m[0], m)
			matchAdamF32Bits(t, "v", a.v[0], v)
		}
	}
}
