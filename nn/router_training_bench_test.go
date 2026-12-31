package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type routerStep func(*backend.Context, string, *tensor.Tensor, *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error)

func routerTape(ctx *backend.Context, kind string, x, ids *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	tape := autograd.NewTapeOn(ctx.Backend)
	ctx = tape.Context()
	var loss *tensor.Tensor
	var err error
	if kind != "z" {
		loss, err = nn.MoEBalanceLoss(ctx, x, ids, 0.01)
		if err != nil {
			return nil, nil, err
		}
	}
	if kind != "balance" {
		z, e := nn.ZLoss(ctx, x, 0.001)
		if e != nil {
			return nil, nil, e
		}
		if loss == nil {
			loss = z
		} else {
			out, e := backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{loss, z}, nil)
			if e != nil {
				return nil, nil, e
			}
			loss = out[0]
		}
	}
	if err = tape.BackwardOnce(loss, []*tensor.Tensor{x}); err != nil {
		return nil, nil, err
	}
	return loss, tape.Grad(x), nil
}

func BenchmarkRouterTraining(b *testing.B) { benchRouterTraining(b, routerTape) }

func routerFixture(rows, width int, dt tensor.Dtype) (*tensor.Tensor, *tensor.Tensor) {
	x := tensor.New(dt, tensor.Shape{rows, width})
	ids := tensor.New(dt, tensor.Shape{rows})
	for i := range x.Numel() {
		x.SetF64(float64((i*71+7)%251-125)/64, i/width, i%width)
	}
	for i := range rows {
		ids.SetF64(float64(i*31%width), i)
		if i%3 == 0 {
			ids.SetF64(0, i)
		}
	}
	return x, ids
}

func benchRouterTraining(b *testing.B, step routerStep) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, shape := range [][2]int{{256, 8}, {4096, 64}, {8192, 128}, {64, 128256}} {
		rows, width := shape[0], shape[1]
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, kind := range []string{"z", "balance", "both"} {
				if width > 128 && kind != "z" {
					continue
				}
				b.Run(fmt.Sprintf("%s-%dx%d-%s", kind, rows, width, dt), func(b *testing.B) {
					x, ids := routerFixture(rows, width, dt)
					b.ReportAllocs()
					for b.Loop() {
						loss, grad, err := step(ctx, kind, x, ids)
						if err != nil || loss == nil || grad == nil {
							b.Fatalf("router gradient: %v", err)
						}
					}
				})
			}
		}
	}
}
