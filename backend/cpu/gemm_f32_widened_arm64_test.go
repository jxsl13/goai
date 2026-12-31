//go:build !goexperiment.simd

package cpu

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestWidenedPortableMatMulBits(t *testing.T) {
	testWidenedMatMulBits(t, matmulWidenedF32NEON, 37, 129, 73)
}

func testWidenedMatMulBits(t *testing.T, kernel func(a, b, out *tensor.Tensor, m, k, n int) bool, m, k, n int) {
	t.Helper()
	for _, layout := range []struct {
		name      string
		left      bool
		right     bool
		exception bool
	}{
		{name: "padded rows"},
		{name: "transposed left", left: true},
		{name: "transposed right", right: true},
		{name: "both transposed", left: true, right: true},
		{name: "NaN replay", left: true, right: true, exception: true},
	} {
		t.Run(layout.name, func(t *testing.T) {
			a := widenedFixture(t, m, k, layout.left, 13)
			b := widenedFixture(t, k, n, layout.right, 31)
			if layout.exception {
				a.Storage().F32()[a.Offset()] = math.Float32frombits(0x7fc00123)
				b.Storage().F32()[b.Offset()] = math.Float32frombits(0x7fc00456)
			}
			acc := make([]float64, m*n)
			gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), acc, 0, m, k, n)

			out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
			if ok := kernel(a, b, out, m, k, n); ok == layout.exception {
				t.Fatalf("widened kernel accepted = %v with exceptional inputs = %v", ok, layout.exception)
			}
			ctx := backend.NewContext().WithBackend(std)
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
				t.Fatal(err)
			}
			for i, value := range out.Storage().F32() {
				want := float32(acc[i])
				if math.Float32bits(value) != math.Float32bits(want) {
					t.Fatalf("element %d = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(want))
				}
			}
		})
	}
}

func widenedFixture(t *testing.T, rows, cols int, transposed bool, seed int) *tensor.Tensor {
	t.Helper()
	if transposed {
		rows, cols = cols, rows
	}
	base := tensor.New(tensor.F32, tensor.Shape{rows + 1, cols + 3})
	for i := range base.Storage().F32() {
		v := float32((i*seed)%97-48) / 17
		if i%19 == 0 {
			v = math.Float32frombits(0x80000000)
		}
		if i%23 == 0 {
			v = math.SmallestNonzeroFloat32
		}
		base.Storage().F32()[i] = v
	}
	view, err := base.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	view, err = view.Slice(1, 1, cols+1)
	if err != nil {
		t.Fatal(err)
	}
	if transposed {
		view, err = view.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
	}
	return view
}

func TestLowRankWidenedMatMul(t *testing.T) {
	// Keep the NaN replay oracle and dispatch on the same row band.
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	for _, shape := range [][3]int{{16, 1024, 8}, {64, 512, 16}, {127, 257, 8}, {129, 513, 16}} {
		testWidenedMatMulBits(t, matmulWidenedF32NEON, shape[0], shape[1], shape[2])
	}
}

func TestTallAdapterGradient(t *testing.T) {
	for _, shape := range [][3]int{{512, 513, 16}, {1024, 1024, 8}} {
		m, k, n := shape[0], shape[1], shape[2]
		a, b := widenedFixture(t, m, k, false, 13), widenedFixture(t, k, n, true, 31)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, -4)
		want := make([]float64, m*n)
		gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, 0, m, k, n)
		if !matmulWidenedF32NEON(a, b, out, m, k, n) {
			t.Fatalf("missed gradient %v", shape)
		}
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
				t.Fatalf("%v element %d got %g want %g", shape, i, v, want[i])
			}
		}
		a.SetF64(math.NaN(), m-1, k-1)
		if matmulWidenedF32NEON(a, b, out, m, k, n) {
			t.Fatal("NaN should trigger replay")
		}
	}
}
