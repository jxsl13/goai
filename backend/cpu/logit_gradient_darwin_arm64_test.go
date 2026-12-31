//go:build !goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestLogitGradientAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	ctx := backend.NewContext().WithBackend(std)
	for _, shape := range [][3]int{
		{8, 2048, 128}, {9, 2049, 160}, {15, 2050, 288}, {16, 2051, 128},
		{17, 2583, 160}, {19, 4096, 288}, {24, 2049, 128}, {31, 2051, 160}, {32, 4096, 288},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		a, b := widenedFixture(t, m, k, false, 13), widenedFixture(t, k, n, true, 31)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
		want := make([]float32, m*n)
		check := func() {
			t.Helper()
			for i, v := range out.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("%v element %d got %08x want %08x", shape, i, math.Float32bits(v), math.Float32bits(want[i]))
				}
			}
		}
		gemmF32(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, m, k, n)
		if !logitGradientAMX(a, b, out, m, k, n) {
			t.Fatalf("%v declined", shape)
		}
		check()
		if m != 17 {
			continue
		}
		a.Storage().F32()[a.Offset()+(m-1)*a.Strides()[0]+k-1] = math.Float32frombits(0x7fc00123)
		b.Storage().F32()[b.Offset()+(n-1)*b.Strides()[1]+k-1] = math.Float32frombits(0x7fc00456)
		if logitGradientAMX(a, b, out, m, k, n) {
			t.Fatal("expected NaN replay")
		}
		gemmF32(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, m, k, n)
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
			t.Fatal(err)
		}
		check()
	}
}
