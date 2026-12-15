package opfixture

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
)

// CheckMaxPool2D verifies that a native F32 kernel matches PyTorch on finite
// padded windows and keeps GoAI's comparison semantics on every backend.
func CheckMaxPool2D(t *testing.T, be backend.Backend) {
	t.Helper()
	if _, ok := be.Kernel(backend.OpMaxPool2D, tensor.F32); !ok {
		t.Fatalf("%s has no native F32 maxpool2d kernel", be.Name())
	}
	_, file, _, _ := runtime.Caller(0)
	fix, err := npz.LoadFile(filepath.Join(filepath.Dir(file), "..", "..", "nn", "testdata", "upsample_pool_torch.npz"))
	if err != nil {
		t.Fatal(err)
	}

	ctx := backend.NewContext().WithBackend(be).WithOpBackend(backend.OpMaxPool2D, be.Name())
	ref := backend.NewContext().WithBackend(backend.Reference())
	x := fix["x"].Cast(tensor.F32)
	for _, a := range []backend.PoolAttrs{
		{Kernel: 3, Stride: 2, Pad: 1}, {Kernel: 2, Stride: 2, Pad: 1},
		{Kernel: 3, Stride: 1, Pad: 1}, {Kernel: 2, Stride: 2},
	} {
		key := fmt.Sprintf("max_k%ds%dp%d", a.Kernel, a.Stride, a.Pad)
		t.Run(key, func(t *testing.T) {
			checkPoolBits(t, runMaxPool(t, ctx, x, a), fix[key].Cast(tensor.F32))
		})
	}
	t.Run("strided", func(t *testing.T) {
		view, err := x.Transpose(2, 3)
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range []backend.PoolAttrs{{Kernel: 3, Pad: 1}, {Kernel: 3, Stride: 4}, {Kernel: 5, Stride: 1, Pad: 2}} {
			checkPoolBits(t, runMaxPool(t, ctx, view, a), runMaxPool(t, ref, view, a))
		}
	})
	t.Run("nonfinite", func(t *testing.T) {
		nan := float32(math.NaN())
		negativeZero := math.Float32frombits(0x80000000)
		negInf := float32(math.Inf(-1))
		posInf := float32(math.Inf(1))
		subnormal := float32(math.SmallestNonzeroFloat32)
		x := tensor.WrapFloat32(tensor.Shape{1, 1, 1, 10}, []float32{
			negativeZero, 0, nan, nan, negInf, posInf, 0, subnormal, -subnormal, negInf,
		})
		a := backend.PoolAttrs{Kernel: 2, Stride: 1, Pad: 1}
		checkPoolBits(t, runMaxPool(t, ctx, x, a), runMaxPool(t, ref, x, a))
	})
	t.Run("interior-and-edges", func(t *testing.T) {
		values := []float32{
			float32(math.Inf(-1)), math.Float32frombits(0x80000000), 0,
			-math.SmallestNonzeroFloat32, math.SmallestNonzeroFloat32,
			math.Float32frombits(0x7f800001), float32(math.NaN()),
		}
		for _, width := range []int{9, 10, 11, 12, 17, 18, 19, 20, 33} {
			for _, height := range []int{3, 4, 5} {
				base := tensor.New(tensor.F32, tensor.Shape{2, 1, width, height})
				for i := range base.Storage().F32() {
					base.Storage().F32()[i] = values[(i*13+i/11)%len(values)]
				}
				x, err := base.Transpose(2, 3)
				if err != nil {
					t.Fatal(err)
				}
				for _, a := range []backend.PoolAttrs{{Kernel: 3, Stride: 2, Pad: 1}, {Kernel: 2, Stride: 2}} {
					checkPoolBits(t, runMaxPool(t, ctx, x, a), runMaxPool(t, ref, x, a))
				}
			}
		}
	})
	t.Run("empty", func(t *testing.T) {
		for _, shape := range []tensor.Shape{{0, 1, 2, 2}, {1, 1, 0, 2}} {
			x := tensor.New(tensor.F32, shape)
			a := backend.PoolAttrs{Kernel: 2, Pad: 1}
			checkPoolBits(t, runMaxPool(t, ctx, x, a), runMaxPool(t, ref, x, a))
		}
	})
	t.Run("invalid", func(t *testing.T) {
		for _, a := range []backend.PoolAttrs{{}, {Kernel: 3, Stride: -1}, {Kernel: 3, Pad: 2}, {Kernel: 11, Stride: 2}} {
			if _, err := backend.Execute(ctx, backend.OpMaxPool2D, []*tensor.Tensor{x}, a); err == nil {
				t.Errorf("accepted invalid maxpool attributes %+v", a)
			}
		}
	})
}

func runMaxPool(t *testing.T, ctx *backend.Context, x *tensor.Tensor, a backend.PoolAttrs) *tensor.Tensor {
	t.Helper()
	y, err := backend.Execute(ctx, backend.OpMaxPool2D, []*tensor.Tensor{x}, a)
	if err != nil {
		t.Fatal(err)
	}
	return y[0]
}

func checkPoolBits(t *testing.T, got, want *tensor.Tensor) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	for i, v := range got.Storage().F32() {
		other := want.Storage().F32()[i]
		if math.Float32bits(v) != math.Float32bits(other) {
			t.Fatalf("element %d = %g (%08x), want %g (%08x)", i, v, math.Float32bits(v), other, math.Float32bits(other))
		}
	}
}
