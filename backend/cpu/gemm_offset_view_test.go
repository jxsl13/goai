package cpu

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestMatmulReadsContiguousViewsAtOffset(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			const rows, features, columns = 17, 65, 7
			a := gemmOffsetSubview(t, dtype, rows, features, 0)
			b := gemmOffsetSubview(t, dtype, features, columns, 0)
			if a.Offset() == 0 || b.Offset() == 0 || matContiguous(a) != a || matContiguous(b) != b {
				t.Fatal("expected contiguous views to keep backing storage and offset")
			}
			checkMatmulViewBits(t, a, b)
			right, err := gemmOffsetSubview(t, dtype, 19, features, 0).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			checkMatmulViewBits(t, a, right)
		})
	}
}

func TestMatmulTransposedLeftVectorViews(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			if dtype == tensor.F32 && f32NativeKernels {
				t.Skip("ordered Float64 accumulation is used by the default Float32 build")
			}
			const rows, features = 37, 259
			base := gemmOffsetSubview(t, dtype, features, rows, 2)
			a, err := base.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			b := gemmOffsetSubview(t, dtype, features, 1, 2)
			checkMatmulViewBits(t, a, b)

			// Operand swapping may affect which NaN payload survives.
			a.SetF64(math.Float64frombits(0x7ff8000020000000), 0, 0)
			b.SetF64(math.Float64frombits(0x7ff8000200000000), 0, 0)
			checkMatmulViewBits(t, a, b)
		})
	}
}

func TestMatmulTransposedLeftNarrowViews(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			if f32NativeKernels && (dtype == tensor.F32 || runtime.GOARCH == "amd64") {
				t.Skip("the native SIMD matrix kernel has its own accumulation contract")
			}
			const rows, features = 37, 259
			base := gemmOffsetSubview(t, dtype, features, rows, 2)
			left, err := base.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for _, cols := range []int{2, 3, 4} {
				var right *tensor.Tensor
				if cols == 3 {
					base := gemmOffsetSubview(t, dtype, cols, features, 2)
					right, err = base.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				} else {
					right = gemmOffsetSubview(t, dtype, features, cols, 2)
				}
				checkMatmulViewBits(t, left, right)
			}
			right := gemmOffsetSubview(t, dtype, features, 3, 2)
			left.SetF64(math.Float64frombits(0x7ff8000020000000), 0, 0)
			right.SetF64(math.Float64frombits(0x7ff8000200000000), 0, 2)
			checkMatmulViewBits(t, left, right)
		})
	}
}

func gemmOffsetSubview(t *testing.T, dtype tensor.Dtype, rows, cols, padding int) *tensor.Tensor {
	t.Helper()
	parent := tensor.New(dtype, tensor.Shape{rows + 1, cols + padding})
	for i := range rows + 1 {
		for j := range cols + padding {
			parent.SetF64(float64((i*37+j*71)%273-136)/31, i, j)
		}
	}
	rowView, err := parent.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	out, err := rowView.Slice(1, padding/2, padding/2+cols)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func checkMatmulViewBits(t *testing.T, a, b *tensor.Tensor) {
	t.Helper()
	ctx := backend.NewContext().WithBackend(std)
	shape := tensor.Shape{a.Shape()[0], b.Shape()[1]}
	got := tensor.Full(a.Dtype(), shape, 71)
	want := tensor.New(a.Dtype(), shape)
	denseA, denseB := tensor.New(a.Dtype(), a.Shape()), tensor.New(b.Dtype(), b.Shape())
	for i := range a.Shape()[0] {
		for j := range a.Shape()[1] {
			denseA.SetF64(a.AtF64(i, j), i, j)
		}
	}
	for i := range b.Shape()[0] {
		for j := range b.Shape()[1] {
			denseB.SetF64(b.AtF64(i, j), i, j)
		}
	}
	if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{got}, nil); err != nil {
		t.Fatal(err)
	}
	if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{denseA, denseB}, []*tensor.Tensor{want}, nil); err != nil {
		t.Fatal(err)
	}
	if a.Dtype() == tensor.F64 {
		if !slices.EqualFunc(got.Storage().F64(), want.Storage().F64(), func(a, b float64) bool {
			return math.Float64bits(a) == math.Float64bits(b)
		}) {
			t.Fatal("Float64 result differs from the dense product")
		}
	} else if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool {
		return math.Float32bits(a) == math.Float32bits(b)
	}) {
		t.Fatal("Float32 result differs from the dense product")
	}
}
