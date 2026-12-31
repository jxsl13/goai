package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkDistillTraining measures temperature-scaled KL and student
// gradients for a fixed teacher. No optimizer or output head is timed.
func BenchmarkDistillTraining(b *testing.B) {
	benchDistillTraining(b, tensor.F32, []tensor.Shape{{128, 8192}, {256, 50000}})
}

func BenchmarkDistillTraining64(b *testing.B) {
	benchDistillTraining(b, tensor.F64, []tensor.Shape{{128, 8192}, {64, 32768}})
}

func benchDistillTraining(b *testing.B, dt tensor.Dtype, shapes []tensor.Shape) {
	for _, shape := range shapes {
		b.Run(fmt.Sprintf("%dx%d", shape[0], shape[1]), func(b *testing.B) {
			student, teacher := tensor.New(dt, shape), tensor.New(dt, shape)
			for i := range student.Numel() {
				student.SetF64(float64(i%251-125)/64, i/shape[1], i%shape[1])
				teacher.SetF64(float64(i%239-119)/64, i/shape[1], i%shape[1])
			}
			b.ReportAllocs()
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
