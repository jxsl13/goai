//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestFloat64AMXMatchesPortable(t *testing.T) {
	if gemmF64AMX == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	for _, values := range []struct {
		name                     string
		a, b                     []float64
		transposedA, transposedB bool
	}{
		{name: "ordinary", a: []float64{-3.2, 0.1, 0.001, 0.125}, b: []float64{1.7, -0.003, 5.3}},
		{name: "transposed left", transposedA: true, a: []float64{-3.2, 0.1, 0.001, 0.125}, b: []float64{1.7, -0.003, 5.3}},
		{name: "transposed right", transposedB: true, a: []float64{-3.2, 0.1, 0.001, 0.125}, b: []float64{1.7, -0.003, 5.3}},
		{name: "subnormal", transposedA: true, transposedB: true, a: []float64{math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 0x1p-1022, -0x1p-1022}, b: []float64{0.25, 2, 4}},
		{name: "small products", a: []float64{0x1p-537, -0x1p-537, math.Copysign(0, -1), 0}, b: []float64{0x1p-537, -0x1p-536, -0x1p-538}},
		{name: "NaN payload replay", a: []float64{math.Inf(1), math.Inf(-1), math.Float64frombits(0x7ff8000000000034), -0.125, 0}, b: []float64{1.5, 0, math.Float64frombits(0x7ff8000000000056), -3.1}},
	} {
		t.Run(values.name, func(t *testing.T) {
			t.Parallel()
			const m, n = 64, 160
			k := 131
			if values.transposedB {
				k = 261
			}
			rng := rand.New(rand.NewPCG(4, 21))
			view := func(rows, cols int, transposed bool, values []float64) *tensor.Tensor {
				if transposed {
					rows, cols = cols, rows
				}
				x := tensor.New(tensor.F64, tensor.Shape{rows + 1, cols + 3})
				for i := range x.Storage().F64() {
					x.Storage().F64()[i] = values[rng.IntN(len(values))]
				}
				x, err := x.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				x, err = x.Slice(1, 2, cols+2)
				if err != nil {
					t.Fatal(err)
				}
				if transposed {
					x, err = x.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				return x
			}
			a, b := view(m, k, values.transposedA, values.a), view(k, n, values.transposedB, values.b)
			out := tensor.Full(tensor.F64, tensor.Shape{m, n}, 77)
			want := make([]float64, m*n)
			gemmF64BandPortable(a.Contiguous().Storage().F64(), b.Contiguous().Storage().F64(), want, 0, m, k, n)

			ctx := backend.NewContext().WithBackend(std)
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
				t.Fatal(err)
			}
			for i, value := range out.Storage().F64() {
				if math.Float64bits(value) != math.Float64bits(want[i]) {
					t.Fatalf("output[%d] = %016x, want %016x", i, math.Float64bits(value), math.Float64bits(want[i]))
				}
			}
		})
	}
}

func TestPackF64AMXTransposePaddedRows(t *testing.T) {
	const features, stride, first = 260, 265, 2
	for _, width := range []int{16, 32} {
		src := make([]float64, (width+first)*stride)
		for i := range src {
			src[i] = float64(i) - 0.125
		}
		src[first*stride+3] = math.Float64frombits(0x7ff8000000000034)
		dst := make([]float64, width*features)
		packF64AMXPanel(dst, src, first, width, features, stride, false)
		for feature := range features {
			for row := range width {
				got := math.Float64bits(dst[feature*width+row])
				want := math.Float64bits(src[(first+row)*stride+feature])
				if got != want {
					t.Fatalf("width %d feature %d row %d = %016x, want %016x", width, feature, row, got, want)
				}
			}
		}
	}
}
