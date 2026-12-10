package tensor

import (
	"fmt"
	"math"
	"testing"
)

func TestWrapFloat32(t *testing.T) {
	backing := []float32{0, 1, 2, 3, 4, 5, 6}
	shape := Shape{2, 3}
	x := WrapFloat32(shape, backing[1:])
	independent := FromFloat32(shape, backing[1:])
	shape[1] = 99
	if !x.Shape().Equal(Shape{2, 3}) || x.Device() != CPU() || x.Dtype() != F32 || !x.IsContiguous() {
		t.Fatal("unexpected wrapped tensor metadata")
	}
	view, err := x.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	view.SetF64(17, 2, 1)
	backing[1] = 9
	if independent.AtF64(0, 0) != 1 || independent.AtF64(1, 2) != 6 {
		t.Fatal("FromFloat32 must keep an independent copy")
	}
	if backing[6] != 17 || view.AtF64(0, 0) != 9 {
		t.Fatal("slice and tensor view must share data")
	}
	shorter := WrapFloat32(Shape{2}, backing[1:3])
	if cap(shorter.Storage().F32()) != 2 {
		t.Fatal("storage exposes elements beyond the supplied slice")
	}
	x.Storage().Release()
	if backing[1] != 9 || backing[6] != 17 || view.Storage().Len() != 0 {
		t.Fatal("release must detach tensor views and preserve the caller's slice")
	}
	for _, data := range [][]float32{nil, {}} {
		empty := WrapFloat32(Shape{2, 0}, data)
		if len(empty.Storage().F32()) != 0 || empty.Numel() != 0 {
			t.Fatal("wrong empty tensor")
		}
	}
	scalar := WrapFloat32(nil, []float32{42})
	if scalar.AtF64() != 42 || scalar.Ndim() != 0 {
		t.Fatal("wrong scalar tensor")
	}
}

func TestWrapFloat32RejectsInvalidShape(t *testing.T) {
	for _, shape := range []Shape{{-1}, {2, 2}, {math.MaxInt, math.MaxInt}} {
		t.Run(shape.String(), func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected invalid shape or element count to panic")
				}
			}()
			WrapFloat32(shape, []float32{1})
		})
	}
}

func BenchmarkFloat32Input(b *testing.B) {
	for _, size := range []int{2048, 8192, 131072} {
		shape := Shape{1, size}
		data := make([]float32, size)
		for _, tc := range []struct {
			name       string
			makeTensor func(Shape, []float32) *Tensor
		}{
			{"copy", FromFloat32}, {"wrap", WrapFloat32},
		} {
			b.Run(fmt.Sprintf("%d/%s", size, tc.name), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					tc.makeTensor(shape, data)
				}
			})
		}
	}
}

func ExampleWrapFloat32() {
	samples := []float32{1, 2, 3, 4}
	frame := WrapFloat32(Shape{2, 2}, samples)
	samples[2] = 9
	fmt.Println(frame.AtF64(1, 0))
	// Output: 9
}
