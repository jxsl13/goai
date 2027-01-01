package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Reproduce the original accessor walk, including destination rounding
// after each sample and division by a non-power-of-two count.
func checkImportance(t *testing.T, samples [][]*tensor.Tensor) {
	t.Helper()
	for _, square := range []bool{false, true} {
		fn := nn.MASImportance
		if square {
			fn = nn.EWCFisher
		}
		out, err := fn(samples)
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != len(samples[0]) {
			t.Fatal("wrong parameter count")
		}
		for k, got := range out {
			p := samples[0][k]
			if got.Dtype() != p.Dtype() || !got.Shape().Equal(p.Shape()) || got.Storage() == p.Storage() {
				t.Fatal("output layout or ownership")
			}
			want := tensor.New(p.Dtype(), p.Shape())
			for _, sample := range samples {
				for i := range p.Numel() {
					idx := tensor.Unravel(i, p.Shape())
					v := sample[k].AtF64(idx...)
					a := want.AtF64(idx...)
					if square {
						a += v * v
					} else {
						a += math.Abs(v)
					}
					want.SetF64(a, idx...)
				}
			}
			for i := range p.Numel() {
				idx := tensor.Unravel(i, p.Shape())
				want.SetF64(want.AtF64(idx...)/float64(len(samples)), idx...)
				a, b := got.AtF64(idx...), want.AtF64(idx...)
				if math.Float64bits(a) != math.Float64bits(b) {
					t.Fatalf("square=%v %v %v at %d got %x want %x", square, p.Dtype(), p.Shape(), i, math.Float64bits(a), math.Float64bits(b))
				}
			}
		}
	}
}

func TestGradientImportance(t *testing.T) {
	dtypes := []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64}
	samples := make([][]*tensor.Tensor, 5)
	for s := range samples {
		for i, dt := range dtypes {
			g := tensor.Randn(dt, uint64(11+s), tensor.Shape{131, 131})
			g.SetF64(math.Inf(-1), 0, 0)
			g.SetF64(math.NaN(), 0, 1)
			g.SetF64(math.Copysign(0, -1), 0, 2)
			samples[s] = append(samples[s], g)
			raw := tensor.Randn(dtypes[(i+s)%4], uint64(30+s), tensor.Shape{18, 1025})
			x, err := raw.Slice(0, 1, 18)
			if err != nil {
				t.Fatal(err)
			}
			x, err = x.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			samples[s] = append(samples[s], x)
		}
		cube, err := tensor.Randn(tensor.F64, uint64(13+s), tensor.Shape{3, 5, 7}).Transpose(1, 2)
		if err != nil {
			t.Fatal(err)
		}
		samples[s] = append(samples[s], cube)
	}
	checkImportance(t, samples)
	checkImportance(t, [][]*tensor.Tensor{samples[0][:1], samples[1][:1], samples[2][:1]})
}

func TestGradientImportanceMany(t *testing.T) {
	samples := make([][]*tensor.Tensor, 3)
	for s := range samples {
		for i := range 32 {
			samples[s] = append(samples[s], tensor.Randn(tensor.BF16, uint64(s+i), tensor.Shape{65, 65}))
		}
	}
	checkImportance(t, samples)
	for _, fn := range []func([][]*tensor.Tensor) ([]*tensor.Tensor, error){nn.EWCFisher, nn.MASImportance} {
		if _, err := fn([][]*tensor.Tensor{samples[0], samples[1][:1]}); err == nil {
			t.Fatal("missing gradients accepted")
		}
	}
}
