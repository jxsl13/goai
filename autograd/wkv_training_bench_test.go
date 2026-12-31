package autograd_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkWKVTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, tc := range []struct {
		seq, d     int
		act, param tensor.Dtype
	}{
		{7, 32, tensor.F32, tensor.F64},
		{8, 32, tensor.F32, tensor.F64},
		{64, 32, tensor.F32, tensor.F64},
		{256, 32, tensor.F32, tensor.F64},
		{512, 32, tensor.F32, tensor.F64},
		{1024, 16, tensor.F32, tensor.F64},
		{2048, 16, tensor.F32, tensor.F64},
		{256, 32, tensor.F64, tensor.F32},
		{256, 32, tensor.F32, tensor.F32},
		{256, 32, tensor.F64, tensor.F64},
		{127, 131, tensor.F32, tensor.F32},
		{129, 131, tensor.F32, tensor.F64},
		{256, 256, tensor.F32, tensor.F32},
		{2048, 128, tensor.F32, tensor.F32},
		{512, 1024, tensor.F32, tensor.F32},
		{512, 1024, tensor.F64, tensor.F64},
	} {
		b.Run(fmt.Sprintf("%dx%d-%v-%v", tc.seq, tc.d, tc.act, tc.param), func(b *testing.B) {
			matrix := func(period int) *tensor.Tensor {
				x := tensor.New(tc.act, tensor.Shape{tc.seq, tc.d})
				for i := range x.Numel() {
					x.SetF64(float64(i*71%period-period/2)/128, i/tc.d, i%tc.d)
				}
				return x
			}
			w, u := tensor.New(tc.param, tensor.Shape{tc.d}), tensor.New(tc.param, tensor.Shape{tc.d})
			for j := range tc.d {
				w.SetF64(float64(1+j%11)/512, j)
				u.SetF64(float64(j%17-8)/16, j)
			}
			inputs := []*tensor.Tensor{matrix(251), matrix(239), w, u}
			grad := matrix(233)
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(cpu)
				y, err := backend.Execute(tape.Context(), backend.OpWKV, inputs, nil)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnceGrad(y[0], grad, inputs); err != nil {
					b.Fatal(err)
				}
				for _, x := range inputs {
					if tape.Grad(x) == nil {
						b.Fatal("missing WKV gradient")
					}
				}
			}
		})
	}
}
