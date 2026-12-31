package autograd_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkSelectiveTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, size := range [][3]int{{32, 64, 8}, {128, 256, 16}, {256, 512, 16}, {256, 128, 64}} {
		l, d, n := size[0], size[1], size[2]
		for _, mode := range []string{"mixed", "fp32", "fp64"} {
			b.Run(fmt.Sprintf("%dx%dx%d-%s", l, d, n, mode), func(b *testing.B) {
				act, param := tensor.F32, tensor.F64
				if mode == "fp32" {
					param = tensor.F32
				}
				if mode == "fp64" {
					act = tensor.F64
				}
				matrix := func(dt tensor.Dtype, rows, cols, period, shift int) *tensor.Tensor {
					x := tensor.New(dt, tensor.Shape{rows, cols})
					for i := range x.Numel() {
						x.SetF64(float64(i*71%period+shift)/128, i/cols, i%cols)
					}
					return x
				}
				skip := tensor.New(param, tensor.Shape{d})
				for j := range d {
					skip.SetF64(float64(j%17-8)/32, j)
				}
				in := []*tensor.Tensor{matrix(act, l, d, 251, -125), matrix(act, l, d, 13, 1), matrix(param, d, n, 59, -64), matrix(act, l, n, 101, -50), matrix(act, l, n, 103, -51), skip}
				grad := matrix(act, l, d, 233, -116)
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					y, err := backend.Execute(tape.Context(), backend.OpSSM, in, nil)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y[0], grad, in); err != nil {
						b.Fatal(err)
					}
					for _, x := range in {
						if tape.Grad(x) == nil {
							b.Fatal("missing scan gradient")
						}
					}
				}
			})
		}
	}
}

// BenchmarkMambaTraining includes projections, convolution, scan, gate
// and the gradients of the input and every trainable block parameter.
func BenchmarkMambaTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	const length, width = 128, 64
	for _, mode := range []string{"mixed", "fp32"} {
		b.Run(mode, func(b *testing.B) {
			m, err := nn.NewMambaBlock(tensor.F32, width, 16, 4, 2, 42)
			if err != nil {
				b.Fatal(err)
			}
			if mode == "mixed" {
				m.ALog = m.ALog.Cast(tensor.F64)
				m.Dskip = m.Dskip.Cast(tensor.F64)
			}
			x := tensor.New(tensor.F32, tensor.Shape{length, width})
			g := tensor.New(tensor.F32, x.Shape())
			for i := range x.Numel() {
				x.Storage().F32()[i] = float32(i*71%251-125) / 128
				g.Storage().F32()[i] = float32(i*71%233-116) / 128
			}
			params := m.Params()
			for j, p := range params {
				for i := range p.Numel() {
					val := float64((i*17+j*31)%251-125) / 2048
					if p.Dtype() == tensor.F32 {
						p.Storage().F32()[i] = float32(val)
					} else {
						p.Storage().F64()[i] = val
					}
				}
			}
			requested := append(params, x)
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(cpu)
				y, err := m.Forward(tape.Context(), x)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnceGrad(y, g, requested); err != nil {
					b.Fatal(err)
				}
				for _, p := range requested {
					if tape.Grad(p) == nil {
						b.Fatal("missing block gradient")
					}
				}
			}
		})
	}
}
