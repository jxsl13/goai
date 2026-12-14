package opfixture

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

// CheckConvTranspose2D checks overlap, grouped channels, asymmetric axis
// parameters, strided operands and output positions with no input taps.
func CheckConvTranspose2D(t *testing.T, be backend.Backend, dtype tensor.Dtype, tol float64) {
	t.Helper()
	if _, ok := be.Kernel(backend.OpConvTranspose2D, dtype); !ok {
		t.Fatalf("%s has no %v transposed convolution kernel", be.Name(), dtype)
	}
	for _, tc := range []struct {
		name      string
		x, w, out tensor.Shape
		attrs     backend.ConvTranspose2DAttrs
		bias      bool
	}{
		{
			name: "overlap", x: tensor.Shape{1, 3, 5, 6}, w: tensor.Shape{3, 2, 3, 3}, out: tensor.Shape{1, 2, 10, 12},
			attrs: backend.ConvTranspose2DAttrs{StrideH: 2, StrideW: 2, PadH: 1, PadW: 1, OutputPadH: 1, OutputPadW: 1},
		},
		{
			name: "grouped", x: tensor.Shape{2, 4, 3, 2}, w: tensor.Shape{4, 3, 2, 3}, out: tensor.Shape{2, 6, 5, 5},
			attrs: backend.ConvTranspose2DAttrs{Groups: 2, StrideH: 2, PadH: 1, PadW: 1, DilationW: 2, OutputPadH: 1, OutputPadW: 1},
			bias:  true,
		},
		{
			name: "empty phases", x: tensor.Shape{1, 2, 2, 2}, w: tensor.Shape{2, 3, 2, 2}, out: tensor.Shape{1, 3, 8, 8},
			attrs: backend.ConvTranspose2DAttrs{StrideH: 4, StrideW: 4, OutputPadH: 2, OutputPadW: 2},
			bias:  true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := transposedConvFixture(t, tc.x, dtype, 19)
			w := transposedConvFixture(t, tc.w, dtype, 31)
			in := []*tensor.Tensor{x, w}
			if tc.bias {
				b := make([]float64, tc.out[1])
				for i := range b {
					b[i] = float64(i-2) / 8
				}
				in = append(in, tensor.FromFloat64(tensor.Shape{len(b)}, b).Cast(dtype))
			}
			read := func(b backend.Backend) *tensor.Tensor {
				t.Helper()
				out, err := backend.Execute(backend.NewContext().WithBackend(b), backend.OpConvTranspose2D, in, tc.attrs)
				if err != nil {
					t.Fatalf("%s: %v", b.Name(), err)
				}
				if !out[0].Shape().Equal(tc.out) {
					t.Fatalf("%s shape %v, want %v", b.Name(), out[0].Shape(), tc.out)
				}
				return out[0].Cast(tensor.F64)
			}
			want, got := read(backend.Reference()), read(be)
			for i, v := range want.Storage().F64() {
				got := got.Storage().F64()[i]
				if diff := math.Abs(got - v); !(diff <= tol*max(1, math.Abs(v))) {
					t.Fatalf("%s result[%d] = %g, reference = %g", be.Name(), i, got, v)
				}
			}
		})
	}
}

func transposedConvFixture(t testing.TB, shape tensor.Shape, dtype tensor.Dtype, step int) *tensor.Tensor {
	t.Helper()
	values := make([]float64, shape.Numel())
	for i := range values {
		values[i] = float64(i*step%43-21) / 32
	}
	base := tensor.FromFloat64(tensor.Shape{shape[0], shape[1], shape[3], shape[2]}, values).Cast(dtype)
	view, err := base.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return view
}
