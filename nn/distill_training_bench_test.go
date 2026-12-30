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
	for _, shape := range []tensor.Shape{{128, 8192}, {256, 50000}} {
		b.Run(fmt.Sprintf("%dx%d", shape[0], shape[1]), func(b *testing.B) {
			student, teacher := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
			s, t := student.Storage().F32(), teacher.Storage().F32()
			for i := range s {
				s[i] = float32(i%251-125) / 64
				t[i] = float32(i%239-119) / 64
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
