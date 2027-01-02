package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTrainingAverage(b *testing.B) {
	for _, tc := range []struct {
		dt         tensor.Dtype
		rows, cols int
		layout     string
	}{
		{tensor.F16, 1024, 512, "dense"},
		{tensor.BF16, 1024, 512, "dense"},
		{tensor.F32, 1024, 512, "dense"},
		{tensor.F64, 1024, 512, "dense"},
		{tensor.BF16, 4096, 16, "offset"},
		{tensor.F32, 4096, 16, "dense"},
		{tensor.F32, 512, 512, "transpose"},
	} {
		name := fmt.Sprintf("%s-%dx%d-%s", tc.dt, tc.rows, tc.cols, tc.layout)
		fixture := func(offset int) *tensor.Tensor {
			rows := tc.rows
			if tc.layout == "offset" {
				rows++
			}
			x := tensor.New(tensor.F32, tensor.Shape{rows, tc.cols})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32((i+offset)%251-125) / 256
			}
			y := x.Cast(tc.dt)
			var err error
			switch tc.layout {
			case "transpose":
				y, err = y.Transpose(0, 1)
			case "offset":
				y, err = y.Slice(0, 1, rows)
			}
			if err != nil {
				b.Fatal(err)
			}
			return y
		}
		p, q := fixture(0), fixture(13)
		b.Run(name+"/EMA", func(b *testing.B) {
			e := nn.NewEMA([]*tensor.Tensor{p}, .999)
			other := q
			b.ReportAllocs()
			for b.Loop() {
				e.Params[0], other = other, e.Params[0]
				if err := e.Update(); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(name+"/SWA", func(b *testing.B) {
			s := nn.NewSWA([]*tensor.Tensor{p})
			other := q
			b.ReportAllocs()
			for b.Loop() {
				s.Params[0], other = other, s.Params[0]
				if err := s.Update(); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(name+"/Init", func(b *testing.B) {
			params := []*tensor.Tensor{p}
			b.ReportAllocs()
			for b.Loop() {
				_ = nn.NewEMA(params, .999)
			}
		})
		b.Run(name+"/Export", func(b *testing.B) {
			e := nn.NewEMA([]*tensor.Tensor{p}, .999)
			e.Params[0] = q
			if err := e.Update(); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				_ = e.Weights()
			}
		})
	}
}
