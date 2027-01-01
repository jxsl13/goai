package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A transposed parameter forces the scalar path. Compare all moments,
// including a short final block and reductions spanning multiple tiles.
func TestAdamMiniMixedBlocks(t *testing.T) {
	for _, types := range [][2]tensor.Dtype{{tensor.F16, tensor.BF16}, {tensor.BF16, tensor.F32}, {tensor.F32, tensor.F16}, {tensor.F64, tensor.BF16}, {tensor.F64, tensor.F64}, {tensor.F16, tensor.F64}, {tensor.F32, tensor.F32}} {
		for _, bs := range []int{1, 17, 127, 128, 257, 1024, 1031, 4096, 4099} {
			t.Run(fmt.Sprintf("%v-%v-%d", types[0], types[1], bs), func(t *testing.T) {
				const rows, cols = 131, 257
				raw := tensor.New(types[0], tensor.Shape{rows + 2, cols})
				raw.SetF64(17, 0, 0)
				raw.SetF64(-9, rows+1, cols-1)
				p, err := raw.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				transposed := func(dt tensor.Dtype) *tensor.Tensor {
					x, err := tensor.New(dt, tensor.Shape{cols, rows}).Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
					return x
				}
				ref := transposed(types[0])
				g := tensor.New(types[1], p.Shape())
				for i := range rows {
					for j := range cols {
						v := float64((i*cols+j)%251-125) / 256
						p.SetF64(v, i, j)
						ref.SetF64(v, i, j)
						g.SetF64(math.Sin(float64(i*cols+j)), i, j)
					}
				}
				build := func(x *tensor.Tensor) *AdamMini {
					return NewAdamMini([]*tensor.Tensor{x}, .003, WithAdamMiniBetas(.83, .951), WithAdamMiniWeightDecay(.07), WithAdamMiniBlockSizes([]int{bs}))
				}
				a, b := build(p), build(ref)
				for step := range 7 {
					grad := g
					if step == 1 {
						grad = transposed(types[1])
						for i := range rows {
							for j := range cols {
								grad.SetF64(float64(i-j)/128, i, j)
							}
						}
					} else if step == 2 {
						grad = tensor.ZerosLike(g)
					}
					fn := func(*tensor.Tensor) *tensor.Tensor { return grad }
					if err := a.Step(fn); err != nil {
						t.Fatal(err)
					}
					if err := b.Step(fn); err != nil {
						t.Fatal(err)
					}
					for i, v := range a.m[0] {
						if math.Float64bits(v) != math.Float64bits(b.m[0][i]) {
							t.Fatalf("step %d momentum %d got %g want %g", step, i, v, b.m[0][i])
						}
						row, col := i/cols, i%cols
						if math.Float64bits(p.AtF64(row, col)) != math.Float64bits(ref.AtF64(row, col)) {
							t.Fatalf("step %d parameter %d differs", step, i)
						}
					}
					for i, v := range a.v[0] {
						if math.Float64bits(v) != math.Float64bits(b.v[0][i]) {
							t.Fatalf("step %d variance %d differs", step, i)
						}
					}
				}
				if raw.AtF64(0, 0) != 17 || raw.AtF64(rows+1, cols-1) != -9 {
					t.Fatal("overwrote padding")
				}
			})
		}
	}
}
