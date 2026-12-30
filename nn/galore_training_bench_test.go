package nn

import (
	"fmt"
	"math/bits"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// BenchmarkGaLoreTraining measures complete updates between basis refreshes.
// A fixed orthonormal Walsh basis makes the projection identical in PyTorch.
func BenchmarkGaLoreTraining(b *testing.B) {
	for _, shape := range []tensor.Shape{{256, 4096}, {4096, 256}} {
		for _, rank := range []int{16, 128} {
			rows, cols := shape[0], shape[1]
			b.Run(fmt.Sprintf("%dx%d/r%d", rows, cols, rank), func(b *testing.B) {
				p, g := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
				pv, gv := p.Storage().F32(), g.Storage().F32()
				for i := range gv {
					pv[i] = float32(i%251-125) / 256
					gv[i] = float32(i%239-119) / 1024
				}
				opt := NewGaLore([]*tensor.Tensor{p}, 1e-3, WithGaLoreRank(rank), WithGaLoreGap(0))
				proj := make([][]float64, rank)
				for k := range proj {
					proj[k] = make([]float64, 256)
					for j := range proj[k] {
						proj[k][j] = float64(1-2*(bits.OnesCount(uint(j&k))%2)) / 16
					}
				}
				n := rank * max(rows, cols)
				opt.st[0] = &galoreState{proj: proj, left: rows <= cols, m: make([]float64, n), v: make([]float64, n)}
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				if err := opt.Step(grad); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if err := opt.Step(grad); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// Exercise actual initialization, full matrix updates and periodic basis
// refresh for both optimizers, including Q-GaLore's default quantization.
func BenchmarkGaLoreRefreshCycle(b *testing.B) {
	for _, name := range []string{"GaLore", "QGaLore"} {
		b.Run(name, func(b *testing.B) {
			p, g := tensor.New(tensor.F32, tensor.Shape{128, 1024}), tensor.New(tensor.F32, tensor.Shape{128, 1024})
			for i := range g.Storage().F32() {
				g.Storage().F32()[i] = float32((i*37)%509-254) / 1024
			}
			grad := func(*tensor.Tensor) *tensor.Tensor { return g }
			b.ReportAllocs()
			for b.Loop() {
				var opt Optimizer
				if name == "GaLore" {
					opt = NewGaLore([]*tensor.Tensor{p}, 1e-3, WithGaLoreRank(16), WithGaLoreGap(4))
				} else {
					opt = NewQGaLore([]*tensor.Tensor{p}, 1e-3, WithQGaLoreRank(16), WithQGaLoreGap(4))
				}
				for range 4 {
					if err := opt.Step(grad); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
