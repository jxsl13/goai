package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestAdafactorOrderedSums(t *testing.T) {
	for _, rows := range []int{1, 2, 3, 4, 5, 7, 16, 19, 513} {
		const cols = 67
		g := make([]float64, rows*cols)
		ri, cj := make([]float64, rows), make([]float64, cols)
		const eps = 1e-5
		for k := range g {
			g[k] = math.Sin(float64(k + 1))
			sq := g[k]*g[k] + eps
			ri[k/cols] += sq
			cj[k%cols] += sq
		}
		r, c := make([]float64, rows), make([]float64, cols)
		adafactorSums(g, r, c, eps)
		checkAdafactorBits(t, "rows", r, ri)
		checkAdafactorBits(t, "columns", c, cj)
	}
}

func checkAdafactorBits(t *testing.T, name string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d want %d", name, len(got), len(want))
	}
	for i, v := range got {
		if math.Float64bits(v) != math.Float64bits(want[i]) {
			t.Fatalf("%s[%d] got %g want %g", name, i, v, want[i])
		}
	}
}

func TestAdafactorMixedState(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, shape := range []tensor.Shape{{1031}, {7, 11, 15}, {17, 67}, {513, 513}} {
			t.Run(fmt.Sprintf("%v-%v", dt, shape), func(t *testing.T) {
				n := shape.Numel()
				makeView := func() *tensor.Tensor {
					padded := shape.Clone()
					padded[0] += 2
					raw := tensor.New(dt, padded)
					left, right := make([]int, len(shape)), make([]int, len(shape))
					right[0] = padded[0] - 1
					raw.SetF64(13, left...)
					raw.SetF64(17, right...)
					v, err := raw.Slice(0, 1, 1+shape[0])
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() {
						if raw.AtF64(left...) != 13 || raw.AtF64(right...) != 17 {
							t.Fatal("overwrote padding")
						}
					})
					return v
				}
				p, g := makeView(), makeView()
				for i := range n {
					idx := tensor.Unravel(i, shape)
					p.SetF64(float64(i%251-125)/256, idx...)
					g.SetF64(float64(i%239-119)/1024, idx...)
				}
				opts := []AdafactorOption{WithAdafactorBeta1(.83), WithAdafactorClip(.15)}
				opt := NewAdafactor([]*tensor.Tensor{p}, opts...)
				refP := p.Contiguous().Cast(tensor.F64)
				ref := NewAdafactor([]*tensor.Tensor{refP}, opts...)
				for step := range 4 {
					grad := g
					if step == 1 && len(shape) == 2 {
						grad, _ = g.Contiguous().Reshape(tensor.Shape{shape[1], shape[0]})
						grad, _ = grad.Transpose(0, 1)
					}
					if step == 2 {
						grad = p
					}
					if step == 3 {
						grad = tensor.ZerosLike(p)
					}
					refG := grad.Contiguous().Cast(tensor.F64)
					if err := ref.Step(func(*tensor.Tensor) *tensor.Tensor { return refG }); err != nil {
						t.Fatal(err)
					}
					rounded := refP.Cast(dt).Cast(tensor.F64)
					copy(refP.Storage().F64(), rounded.Storage().F64())
					if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return grad }); err != nil {
						t.Fatal(err)
					}
					checkAdafactorBits(t, "parameter", p.Contiguous().Cast(tensor.F64).Storage().F64(), refP.Storage().F64())
					checkAdafactorBits(t, "R", opt.r[0], ref.r[0])
					checkAdafactorBits(t, "C", opt.c[0], ref.c[0])
					checkAdafactorBits(t, "V", opt.v[0], ref.v[0])
					checkAdafactorBits(t, "M", opt.m[0], ref.m[0])
				}
			})
		}
	}
}
