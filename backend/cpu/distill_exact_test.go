package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestDistillExactLogTiles(t *testing.T) {
	for _, width := range []int{1, 31, 32, 127, 128, 511, 512, 513, 4097} {
		for _, temp := range []float64{0.25, 1.7, 2} {
			const rows = 9
			shape := tensor.Shape{rows, width}
			s, p := tensor.New(tensor.F64, shape), tensor.New(tensor.F64, shape)
			a, b := s.Storage().F64(), p.Storage().F64()
			for i := range a {
				a[i] = math.Sin(float64(i)*0.82) * 13
				b[i] = math.Cos(float64(i)*0.71) * 15
			}
			for _, extreme := range []bool{false, true} {
				if extreme {
					a[0] = -2000
					b[0] = -2000
					b[len(b)-1] = -2000
				}
				want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpDistill, []*tensor.Tensor{s, p}, backend.DistillAttrs{Temperature: temp})
				if err != nil {
					t.Fatal(err)
				}
				got := distillExact(a, b, rows, width, temp)
				if math.Float64bits(got) != math.Float64bits(want[0].AtF64()) {
					t.Fatalf("width=%d temp=%g extreme=%t got %x want %x", width, temp, extreme, got, want[0].AtF64())
				}
			}
		}
	}
}
