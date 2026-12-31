package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkDistillTraining measures temperature-scaled KL and student
// gradients for a fixed teacher. No optimizer or output head is timed.
func BenchmarkDistillTraining(b *testing.B)   { benchDistillTraining(b, tensor.F32, 0, nil) }
func BenchmarkDistillTraining64(b *testing.B) { benchDistillTraining(b, tensor.F64, 0, nil) }
func BenchmarkDistillPadded(b *testing.B)     { benchDistillTraining(b, tensor.F32, 64, nil) }

type distillStep func(*backend.Context, *tensor.Tensor, *tensor.Tensor, float64) (*tensor.Tensor, *tensor.Tensor, error)

func benchDistillTraining(b *testing.B, dt tensor.Dtype, padding int, direct distillStep) {
	shapes := []tensor.Shape{{128, 8192}, {256, 50000}}
	if dt == tensor.F64 {
		shapes = []tensor.Shape{{128, 8192}, {64, 32768}}
	}
	for _, shape := range shapes {
		b.Run(fmt.Sprintf("%dx%d", shape[0], shape[1]), func(b *testing.B) {
			logits := func(period int) *tensor.Tensor {
				buf := tensor.New(dt, tensor.Shape{shape[0], shape[1] + padding})
				x, err := buf.Slice(1, 0, shape[1])
				if err != nil {
					b.Fatal(err)
				}
				for i := range x.Numel() {
					x.SetF64(float64(i%period-period/2)/64, i/shape[1], i%shape[1])
				}
				return x
			}
			student, teacher := logits(251), logits(239)
			b.ReportAllocs()
			if direct != nil {
				ctx := backend.NewContext()
				for b.Loop() {
					if _, g, err := direct(ctx, student, teacher, 2); err != nil || g == nil {
						b.Fatalf("gradient unavailable: %v", err)
					}
				}
				return
			}
			for b.Loop() {
				tape := autograd.NewTape()
				loss, err := nn.DistillLoss(tape.Context(), student, teacher, 2)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnce(loss, []*tensor.Tensor{student}); err != nil {
					b.Fatal(err)
				}
				if tape.Grad(student) == nil {
					b.Fatal("no student gradient")
				}
			}
		})
	}
}
