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

// Exercise multiple reduction blocks, a three-feature tail and strided
// offset inputs. Check sampled coordinates against one ordered FP64 dot.
func TestWideLogitGradientAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, k, n = 64, 32771, 128
	a, b := widenedFixture(t, m, k, false, 13), widenedFixture(t, k, n, true, 31)
	x, w := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():]
	lda, ldb := a.Strides()[0], b.Strides()[1]
	out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
	// Summing separate FP32 blocks would lose the small residual.
	for f := range k {
		x[f] = 0
		w[f] = 1
	}
	x[0], x[1], x[k-1] = 1<<25, 1, -1<<25
	for trial := range 2 {
		if !matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatal("wide gradient declined")
		}
		for _, row := range []int{0, 1, 15, 16, 31, 32, m - 1} {
			for _, col := range []int{0, 1, 31, 32, 63, 64, n - 1} {
				var sum float64
				for f := range k {
					sum += float64(x[row*lda+f]) * float64(w[col*ldb+f])
				}
				if got := out.Storage().F32()[row*n+col]; math.Float32bits(got) != math.Float32bits(float32(sum)) {
					t.Fatalf("trial %d [%d,%d] got %x want %x", trial, row, col, got, float32(sum))
				}
			}
		}
		x[k-1] = 0
	}
	w[(n-1)*ldb+k-1] = float32(math.NaN())
	if matmulWidenedF32AMX(a, b, out, m, k, n) {
		t.Fatal("NaN in final panel should request replay")
	}
}
