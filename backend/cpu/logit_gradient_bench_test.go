package cpu_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// The hidden gradient in a sparse language-model loss is dLogits Wᵀ.
// Keep W in training layout and include allocation of the result.
func BenchmarkLogitGradient(b *testing.B) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	for _, shape := range [][3]int{
		{1, 8192, 128}, {4, 8192, 128}, {8, 8192, 128}, {16, 8192, 128}, {24, 8192, 128}, {32, 8192, 128},
		{16, 4096, 256}, {16, 32768, 512}, {16, 128256, 128}, {32, 32768, 128},
		{64, 32768, 128}, {128, 32768, 256}, {128, 32771, 256}, {256, 16384, 512}, {64, 128256, 128},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		b.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(b *testing.B) {
			matrix := func(r, c, p int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{r, c})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i%p-p/2) / 1024
				}
				return x
			}
			a, w := matrix(m, k, 251), matrix(n, k, 239)
			wt, err := w.Transpose(0, 1)
			if err != nil {
				b.Fatal(err)
			}
			in := []*tensor.Tensor{a, wt}
			if _, err = backend.Execute(ctx, backend.OpMatMul, in, nil); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err = backend.Execute(ctx, backend.OpMatMul, in, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Xᵀ dLogits for ordinary heads and dLogitsᵀ X for tied weights.
func BenchmarkHeadGradient(b *testing.B) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	for _, k := range []int{1, 2, 3, 4, 7, 8, 12, 16, 24, 32} {
		for _, tied := range []bool{false, true} {
			m, n := 128, 8192
			if tied {
				m, n = n, m
			}
			b.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(b *testing.B) {
				x := tensor.New(tensor.F32, tensor.Shape{k, m})
				y := tensor.New(tensor.F32, tensor.Shape{k, n})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i%251-125) / 1024
				}
				for i := range y.Storage().F32() {
					y.Storage().F32()[i] = float32(i%239-119) / 1024
				}
				xt, err := x.Transpose(0, 1)
				if err != nil {
					b.Fatal(err)
				}
				in := []*tensor.Tensor{xt, y}
				if _, err = backend.Execute(ctx, backend.OpMatMul, in, nil); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if _, err = backend.Execute(ctx, backend.OpMatMul, in, nil); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
