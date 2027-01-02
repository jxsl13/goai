package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkAdapterProducts(b *testing.B) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	for _, shape := range [][3]int{{16, 1024, 8}, {64, 512, 16}, {128, 256, 8}, {128, 512, 16}, {32, 1024, 16}} {
		m, d, r := shape[0], shape[1], shape[2]
		matrix := func(h, w int) *tensor.Tensor { return tensor.Randn(tensor.F32, 42, tensor.Shape{h, w}) }
		x, a, bb, xa, dy, dxa := matrix(m, d), matrix(d, r), matrix(r, d), matrix(m, r), matrix(m, d), matrix(m, r)
		xt, _ := x.Transpose(0, 1)
		bt, _ := bb.Transpose(0, 1)
		xat, _ := xa.Transpose(0, 1)
		for _, tc := range []struct {
			name        string
			left, right *tensor.Tensor
		}{
			{"down", x, a}, {"up", xa, bb}, {"db", xat, dy}, {"dxa", dy, bt}, {"da", xt, dxa},
		} {
			b.Run(fmt.Sprintf("%dx%dx%d/%s", m, d, r, tc.name), func(b *testing.B) {
				in := []*tensor.Tensor{tc.left, tc.right}
				out := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{tc.left.Shape()[0], tc.right.Shape()[1]})}
				if err := backend.ExecuteInto(ctx, backend.OpMatMul, in, out, nil); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if err := backend.ExecuteInto(ctx, backend.OpMatMul, in, out, nil); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
