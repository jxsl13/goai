package cpu_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Include both backend calls and the allocation of the logit gradient.
func BenchmarkLanguageLoss(b *testing.B) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range [][2]int{{8, 8192}, {16, 32768}, {8, 128256}, {15, 8193}, {128, 256}} {
			rows, cols := shape[0], shape[1]
			for _, smooth := range []bool{false, true} {
				b.Run(fmt.Sprintf("%v-%dx%d-smooth%t", dt, rows, cols, smooth), func(b *testing.B) {
					logits := tensor.New(dt, tensor.Shape{rows, cols})
					labels := tensor.New(dt, tensor.Shape{rows})
					for i := range rows {
						labels.SetF64(float64((71*i+3)%cols), i)
						for j := range cols {
							logits.SetF64(float64((i*cols+j)%251-125)/32, i, j)
						}
					}
					attrs := backend.CrossEntropyAttrs{}
					if smooth {
						attrs.LabelSmoothing = 0.1
					}
					in := []*tensor.Tensor{logits, labels, tensor.Full(dt, tensor.Shape{}, 1)}
					b.ReportAllocs()
					for b.Loop() {
						if _, err := backend.Execute(ctx, backend.OpCrossEntropy, in[:2], attrs); err != nil {
							b.Fatal(err)
						}
						if _, err := backend.Execute(ctx, backend.OpCrossEntropyBackward, in, attrs); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

func BenchmarkLanguageSoftmax(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range [][2]int{{1, 32768}, {32, 2048}, {16, 32768}, {512, 512}} {
			rows, cols := shape[0], shape[1]
			b.Run(fmt.Sprintf("%v-%dx%d", dt, rows, cols), func(b *testing.B) {
				logits := tensor.New(dt, tensor.Shape{rows, cols})
				for i := range rows {
					for j := range cols {
						logits.SetF64(float64((i*cols+j)%251-125)/32, i, j)
					}
				}
				benchOn(b, backend.CPU, backend.OpSoftmax, logits)
			})
		}
	}
}
