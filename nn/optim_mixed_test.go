package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMixedOptimizerTrajectory(t *testing.T) {
	types := []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64}
	for _, pd := range types {
		for _, gd := range types {
			for _, transpose := range []bool{false, true} {
				if !transpose && pd == gd && !pd.IsFloat16() {
					continue
				}
				for _, name := range []string{"adamw", "sgd", "momentum", "lion"} {
					t.Run(fmt.Sprintf("%s/%v-%v/transpose=%t", name, pd, gd, transpose), func(t *testing.T) {
						checkMixedOptimizer(t, name, pd, gd, transpose)
					})
				}
			}
		}
	}
}

// Keep the oracle parameter strided to exercise the original scalar
// indexing path even when a strided gradient can now be gathered.
func checkMixedOptimizer(t *testing.T, name string, pd, gd tensor.Dtype, transpose bool) {
	const rows, cols = 5, 211
	shape := tensor.Shape{rows, cols}
	dense := func(dt tensor.Dtype) *tensor.Tensor {
		x := tensor.New(dt, tensor.Shape{rows + 2, cols})
		y, err := x.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	p, g := dense(pd), dense(gd)
	if transpose {
		g = mustTransposedView(t, gd, shape)
	}
	ref, grad := mustTransposedView(t, pd, shape), mustTransposedView(t, gd, shape)
	for i := range shape.Numel() {
		x := math.Sin(float64(i) * 0.07)
		p.SetF64(x, i/cols, i%cols)
		ref.SetF64(x, i/cols, i%cols)
	}
	makeOpt := func(x *tensor.Tensor) nn.StatefulOptimizer {
		ps := []*tensor.Tensor{x}
		switch name {
		case "adamw":
			a := nn.NewAdamW(ps, 0.007, 0.095)
			a.Beta1, a.Beta2, a.Eps = 0.87, 0.96, 3e-7
			return a
		case "sgd":
			return nn.NewSGD(ps, 0.07, 0)
		case "momentum":
			return nn.NewSGD(ps, 0.07, 0.87)
		default:
			return nn.NewLion(ps, 0.003, nn.WithLionWeightDecay(0.05))
		}
	}
	fast, slow := makeOpt(p), makeOpt(ref)
	for step := range 6 {
		for i := range shape.Numel() {
			v := math.Cos(float64(i)*0.37+float64(step)) / 7
			if i == 0 {
				v = math.Copysign(0, -1)
			}
			if step == 4 && i == 93 {
				v = math.Float64frombits(0x7ff8123400000000)
			}
			if step == 5 && i == 1026 {
				v = math.Inf(-1)
			}
			g.SetF64(v, i/cols, i%cols)
			grad.SetF64(v, i/cols, i%cols)
		}
		run := func(opt nn.StatefulOptimizer, y *tensor.Tensor) {
			if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor {
				if step == 2 {
					return nil
				}
				return y
			}); err != nil {
				t.Fatal(err)
			}
		}
		run(fast, g)
		run(slow, grad)
		for i := range shape.Numel() {
			r, c := i/cols, i%cols
			a, b := p.AtF64(r, c), ref.AtF64(r, c)
			if math.Float64bits(a) != math.Float64bits(b) {
				t.Fatalf("step %d p[%d] got %x want %x", step, i, a, b)
			}
			if math.Float64bits(g.AtF64(r, c)) != math.Float64bits(grad.AtF64(r, c)) {
				t.Fatal("gradient mutated")
			}
		}
		expected := slow.State()
		actual := fast.State()
		if len(actual) != len(expected) {
			t.Fatal("state size mismatch")
		}
		for k, got := range actual {
			want := expected[k].Storage().F64()
			for i, v := range got.Storage().F64() {
				if math.Float64bits(v) != math.Float64bits(want[i]) {
					t.Fatalf("step %d %s[%d] got %x want %x", step, k, i, v, want[i])
				}
			}
		}
	}
}

func TestMixedOptimizerOverlappingHalfViews(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		x := tensor.Ones(dt, tensor.Shape{1030})
		p, err := x.Slice(0, 1, 1030)
		if err != nil {
			t.Fatal(err)
		}
		g, err := x.Slice(0, 0, 1029)
		if err != nil {
			t.Fatal(err)
		}
		opt := nn.NewSGD([]*tensor.Tensor{p}, 1, 0)
		if err = opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
		for i := range p.Numel() {
			if p.AtF64(i) != float64(i%2) {
				t.Fatalf("%v changed overlap order at %d", dt, i)
			}
		}
	}
}

// Separate WrapFloat32 calls can share memory even though their Storage
// objects differ. The scalar walk reads earlier writes through the view.
func TestMixedOptimizerWrappedOverlap(t *testing.T) {
	for _, offset := range []int{0, 1} {
		backing := []float32{1, 2, 3, 4, 5}
		shape := tensor.Shape{2, 2}
		p := tensor.WrapFloat32(shape, backing[offset:offset+4])
		g, err := tensor.WrapFloat32(shape, backing[:4]).Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{1, 2, 3, 4, 5}
		for i := range 4 {
			want[offset+i] -= want[(i%2)*2+i/2]
		}
		if err = nn.NewSGD([]*tensor.Tensor{p}, 1, 0).Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			if backing[i] != v {
				t.Fatalf("offset %d got %v want %v", offset, backing, want)
			}
		}
	}
}
