package deltarule

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// An extra zero value channel selects the scalar code. Its zero cotangent
// contributes nothing to shared gradients and leaves the other rows intact.
func TestDeltaQuadParity(t *testing.T) {
	for _, size := range [][3]int{{1, 16, 32}, {9, 20, 36}, {99, 19, 32}, {137, 64, 64}} {
		l, k, v := size[0], size[1], size[2]
		for _, gated := range []bool{false, true} {
			compute := func(width int) []*tensor.Tensor {
				matrix := func(cols, used, salt int) *tensor.Tensor {
					x := tensor.New(tensor.F32, tensor.Shape{l, cols})
					for i := range l {
						for j := range used {
							x.Storage().F32()[i*cols+j] = float32(((i*97+j*31+salt)%251)-125) / 1021
						}
					}
					return x
				}
				in := []*tensor.Tensor{matrix(k, k, 1), matrix(k, k, 97), matrix(width, v, 19), matrix(1, 1, 7)}
				if gated {
					in = append(in, matrix(1, 1, 3))
				}
				for i := range l {
					in[3].Storage().F32()[i] += 0.55
					if gated {
						in[4].Storage().F32()[i] += 0.88
					}
				}
				n := len(in)
				out := make([]*tensor.Tensor, n+1)
				out[0] = tensor.New(tensor.F32, in[2].Shape())
				for i, x := range in {
					out[i+1] = tensor.New(tensor.F32, x.Shape())
				}
				schedule := func(n, _ int, work func(int, int)) { parallel.Rows(n, work) }
				run[float32](in, out[:1], l, k, width, n, schedule)
				run[float32](append(in, matrix(width, v, 41)), out[1:], l, k, width, n, schedule)
				return out
			}
			got, want := compute(v), compute(v+1)
			for o, x := range got {
				for i := range l {
					for j := range x.Shape()[1] {
						a := x.Storage().F32()[i*x.Shape()[1]+j]
						b := want[o].Storage().F32()[i*want[o].Shape()[1]+j]
						if math.Float32bits(a) != math.Float32bits(b) {
							t.Fatalf("shape %v gated %t output %d [%d,%d] got %g want %g", size, gated, o, i, j, a, b)
						}
					}
				}
			}
		}
	}
}
