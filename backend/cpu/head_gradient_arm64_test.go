//go:build !goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestShortHeadGradientBits(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	for _, shape := range [][3]int{
		{1024, 16, 8}, {512, 64, 16}, {256, 128, 8}, {132, 65, 16},
		{32, 1, 2048}, {1024, 1, 64}, {132, 2, 520}, {1028, 3, 72}, {128, 4, 8192},
		{8192, 5, 128}, {36, 6, 2048}, {4096, 7, 128}, {128, 8, 4096}, {32, 9, 4096}, {68, 12, 4104},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		a, b := widenedFixture(t, m, k, true, 13), widenedFixture(t, k, n, false, 31)
		x, y := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():]
		// Non-finite padding is outside both views. The final product tests overflow.
		x[m] = float32(math.NaN())
		y[n] = float32(math.Inf(1))
		x[(k-1)*a.Strides()[1]+m-1] = math.MaxFloat32
		y[(k-1)*b.Strides()[0]+n-1] = math.MaxFloat32
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
		want := make([]float32, m*n)
		for _, bad := range []bool{false, true} {
			if bad {
				x[0] = math.Float32frombits(0x7fc00123)
				y[0] = math.Float32frombits(0x7fc00456)
			}
			gemmF32(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, m, k, n)
			if ok := shortHeadGradient(a, b, out, m, k, n); ok == bad {
				t.Fatalf("%v accepted=%v bad=%v", shape, ok, bad)
			}
			if bad {
				if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
			}
			for i, v := range out.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("%v bad=%v element %d got %08x want %08x", shape, bad, i, math.Float32bits(v), math.Float32bits(want[i]))
				}
			}
		}
	}
}

func TestShortHeadGradientFallback(t *testing.T) {
	for _, shape := range [][3]int{{33, 4, 2048}, {32, 4, 2049}, {32, 4, 128}, {4096, 9, 128}, {128, 13, 4096}} {
		m, k, n := shape[0], shape[1], shape[2]
		a, b := widenedFixture(t, m, k, true, 13), widenedFixture(t, k, n, false, 31)
		if shortHeadGradient(a, b, nil, m, k, n) {
			t.Fatalf("unexpected fast path for %v", shape)
		}
	}
}
